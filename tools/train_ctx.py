"""Context-aware component classifier.

A tight crop of one stroke is ambiguous in isolation.  The same crop is almost
always unambiguous once you know *where* it sits inside the glyph, so this model
sees:

    channel 0 : the component crop
    channel 1 : the whole glyph
    + a 4-vector giving the component box in normalised glyph coordinates

Motivation from the zero-shot literature: RSST (arXiv 2211.13518) decodes
radical *structures and regions* before strokes, and the 2026 local-grounding
work (arXiv 2610.09449) shows that global-only alignment fails precisely on
subtle local radicals.  Spatial context is the cheap way to inject that.

Usage::

    python -m tools.train_ctx --epochs 22
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class CtxCrops(Dataset):
    """(crop, glyph, box) -> label."""

    def __init__(self, crops: Path, tag: str):
        self.x = np.load(crops / f"{tag}.npy", mmap_mode="r")
        self.y = np.load(crops / f"{tag}.labels.npy", mmap_mode="r")
        self.g = np.load(crops / f"{tag}.glyph.npy", mmap_mode="r")
        self.b = np.load(crops / f"{tag}.boxes.npy", mmap_mode="r")
        self.gi = np.load(crops / f"{tag}.glyphimgs.npy", mmap_mode="r")

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i):
        crop = torch.from_numpy(np.ascontiguousarray(self.x[i])).float()
        glyph = torch.from_numpy(np.ascontiguousarray(self.gi[int(self.g[i])])).float()
        box = torch.from_numpy(np.ascontiguousarray(self.b[i])).float()
        return crop.unsqueeze(0) / 127.5 - 1.0, glyph.unsqueeze(0) / 127.5 - 1.0, box, int(self.y[i])


class CtxCNN(nn.Module):
    def __init__(self, n_classes: int, depth: int = 5, width: int = 48, dim: int = 384, box_dim: int = 32):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.GELU(),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.GELU(),
                nn.MaxPool2d(2),
            )

        chans = [width]
        while len(chans) < depth:
            chans.append(min(dim, chans[-1] * 2))
        layers = [block(2, chans[0])]
        for a, b in zip(chans, chans[1:]):
            layers.append(block(a, b))
        self.net = nn.Sequential(*layers)
        self.box_mlp = nn.Sequential(nn.Linear(4, box_dim), nn.GELU(), nn.Linear(box_dim, box_dim))
        self.head = nn.Linear(chans[-1] + box_dim, n_classes)

    def forward(self, crop, glyph, box):
        x = torch.cat([crop, glyph], dim=1)
        x = self.net(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = torch.cat([x, self.box_mlp(box)], dim=1)
        return self.head(x)


def augment(crop, glyph, box, gen):
    """Jitter both views together so the crop stays consistent with the glyph."""
    B = crop.shape[0]
    dev = crop.device
    ang = (torch.rand(B, generator=gen, device=dev) - 0.5) * 0.20
    scale = 1.0 + (torch.rand(B, generator=gen, device=dev) - 0.5) * 0.18
    tx = (torch.rand(B, generator=gen, device=dev) - 0.5) * 0.10
    ty = (torch.rand(B, generator=gen, device=dev) - 0.5) * 0.10
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], -1), torch.stack([sin, cos, ty], -1)], 1)

    def warp(t):
        grid = F.affine_grid(theta, t.shape, align_corners=False)
        return F.grid_sample(t, grid, align_corners=False, padding_mode="border")

    # the box moves with the same transform
    cx = box[:, 0] + box[:, 2] / 2
    cy = box[:, 1] + box[:, 3] / 2
    nx = cos * (cx - 0.5) - sin * (cy - 0.5) + tx + 0.5
    ny = sin * (cx - 0.5) + cos * (cy - 0.5) + ty + 0.5
    nw = box[:, 2] * scale
    nh = box[:, 3] * scale
    nbox = torch.stack([nx - nw / 2, ny - nh / 2, nw, nh], dim=1)
    return warp(crop), warp(glyph), nbox


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="temp/crops_bal72")
    ap.add_argument("--tag", default="train_72")
    ap.add_argument("--holdout", default="extj_72")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="Initialise weights from this checkpoint (pretrain -> finetune)")
    ap.add_argument("--out", default="checkpoints/ctx_cnn.pt")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    crops = Path(args.crops)
    meta = json.loads((crops / f"{args.tag}.json").read_text(encoding="utf-8"))
    classes: list[str] = meta["classes"]
    ho_meta = json.loads((crops / f"{args.holdout}.json").read_text(encoding="utf-8"))

    train_ds = CtxCrops(crops, args.tag)
    ho_ds = CtxCrops(crops, args.holdout)
    print(f"train crops {len(train_ds)}  classes {len(classes)}  extj crops {len(ho_ds)}  extj glyphs {len(ho_meta['glyphs'])}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model = CtxCNN(len(classes), depth=args.depth, width=args.width, dim=args.dim).to(device)
    if args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(init["state_dict"], strict=False)
        print(f"initialised from {args.init} (missing={len(missing)}, unexpected={len(unexpected)})")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = len(train_ds) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, args.epochs * steps))
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    gen = torch.Generator(device=device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total = correct = 0
        run = 0.0
        for i, (crop, glyph, box, y) in enumerate(loader):
            crop = crop.to(device, non_blocking=True)
            glyph = glyph.to(device, non_blocking=True)
            box = box.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            crop, glyph, box = augment(crop, glyph, box, gen)
            logits = model(crop, glyph, box)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * y.numel()
            total += y.numel()
            correct += (logits.argmax(-1) == y).sum().item()
            if (i + 1) % 250 == 0:
                print(f"  e{epoch} {i+1}/{steps} loss {run/total:.4f} acc {correct/total:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        print(f"epoch {epoch}: loss {run/total:.4f} train acc {correct/total:.4f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save({"state_dict": model.state_dict(), "labels": classes, "size": meta["size"],
                "depth": args.depth, "width": args.width, "dim": args.dim}, args.out)

    # ── held-out evaluation ─────────────────────────────────────────
    model.eval()
    ho_loader = DataLoader(ho_ds, batch_size=1024, shuffle=False, num_workers=2)
    topk = np.zeros(6, dtype=np.int64)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for crop, glyph, box, y in ho_loader:
            idx = model(crop.to(device), glyph.to(device), box.to(device)).topk(6, dim=-1).indices.cpu()
            preds.append(idx.numpy())
            yb = y.numpy()
            for k in range(6):
                topk[k] += int((idx[:, :k + 1].numpy() == yb[:, None]).any(1).sum())
    pred = np.concatenate(preds)
    n = len(pred)
    print("\nExtJ leaf accuracy:")
    for k in range(6):
        print(f"  top-{k+1}: {topk[k] / n:.4f}")

    gid = np.load(crops / f"{args.holdout}.glyph.npy", mmap_mode="r")
    ok: dict[int, bool] = {}
    for p, t, g in zip(pred[:, 0], ho_ds.y, gid):
        ok[int(g)] = ok.get(int(g), True) and (p == t)
    glyph_ok = sum(1 for v in ok.values() if v)
    n_glyph = max(1, len(ho_meta["glyphs"]))
    print(f"ExtJ glyph accuracy (all leaves correct): {glyph_ok / n_glyph:.4f}  ({n_glyph} glyphs)")

    out = {
        "classes": len(classes),
        "leaf_top1": round(topk[0] / n, 4),
        "leaf_top5": round(topk[4] / n, 4),
        "glyph_acc": round(glyph_ok / n_glyph, 4),
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
