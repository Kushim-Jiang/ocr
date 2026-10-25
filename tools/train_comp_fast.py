"""Train a component classifier from pre-extracted crops and score CJK Ext J.

``tools/precompute_crops`` writes a flat memmap of component crops, so an epoch
here is a pure GPU pass instead of ~800k PNG opens.

Reported on the held-out block (Ext J), with the IDS structure given:
  leaf_acc   correct component crops
  glyph_acc  glyphs whose whole predicted IDS equals the target

Usage::

    python -m tools.train_comp_fast --epochs 12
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


class MemmapCrops(Dataset):
    """Crops stored as a flat array.

    ``in_ram`` loads the whole array into memory — with fork/spawn workers each
    worker would otherwise map the same file and the page cache thrashes as soon
    as the dataset exceeds free RAM (observed: 10x slowdown).
    """

    def __init__(self, npy: Path, lpy: Path, train: bool, in_ram: bool = False, limit: int = 0):
        self.x = np.load(npy, mmap_mode=None if in_ram else "r")
        self.y = np.load(lpy, mmap_mode=None if in_ram else "r")
        if limit and limit < self.x.shape[0]:
            self.x = self.x[:limit]
            self.y = self.y[:limit]
        self.train = train

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i):
        a = torch.from_numpy(np.ascontiguousarray(self.x[i])).float()
        return (a / 127.5 - 1.0).unsqueeze(0), int(self.y[i])


class ComponentCNN(nn.Module):
    def __init__(self, n_classes: int, dim: int = 128, depth: int = 3, width: int = 32):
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
        layers = [block(1, chans[0])]
        for a, b in zip(chans, chans[1:]):
            layers.append(block(a, b))
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(chans[-1], n_classes)

    def forward(self, x):
        x = self.net(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random small shifts, scale and slight rotation on the GPU."""
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, generator=gen, device=dev) - 0.5) * (2 * 0.14)  # ±8°
    scale = 1.0 + (torch.rand(B, generator=gen, device=dev) - 0.5) * 0.2
    tx = (torch.rand(B, generator=gen, device=dev) - 0.5) * 0.12
    ty = (torch.rand(B, generator=gen, device=dev) - 0.5) * 0.12
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack(
        [torch.stack([cos, -sin, tx], -1), torch.stack([sin, cos, ty], -1)], 1
    )
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="border")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="temp/crops")
    ap.add_argument("--tag", default="train_56")
    ap.add_argument("--holdout", default="extj_56")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--in-ram", action="store_true", help="Load crops fully into RAM (use with --workers 0)")
    ap.add_argument("--limit", type=int, default=0, help="Use only the first N training crops")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--out", default="checkpoints/comp_cnn.pt")
    ap.add_argument("--equiv", action="store_true",
                    help="set-target loss: credit every class that equivalently describes the same part")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    crops = Path(args.crops)
    meta = json.loads((crops / f"{args.tag}.json").read_text(encoding="utf-8"))
    classes: list[str] = meta["classes"]
    ho_meta = json.loads((crops / f"{args.holdout}.json").read_text(encoding="utf-8"))

    train_ds = MemmapCrops(
        crops / f"{args.tag}.npy", crops / f"{args.tag}.labels.npy", True, args.in_ram, args.limit
    )
    ho_ds = MemmapCrops(crops / f"{args.holdout}.npy", crops / f"{args.holdout}.labels.npy", False)
    print(f"train crops {len(train_ds)}  classes {len(classes)}  extj crops {len(ho_ds)}  extj glyphs {len(ho_meta['glyphs'])}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model = ComponentCNN(len(classes), dim=args.dim, depth=args.depth, width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    mask = None
    if args.equiv:
        from tools.target_set import group_mask

        t0 = time.time()
        m = torch.tensor(group_mask(classes), dtype=torch.bool, device=device)
        mask = m
        sizes = m.sum(1).tolist()
        sizes.sort()
        multi = sum(1 for s in sizes if s > 1)
        print(
            f"equivalence groups: {multi}/{len(classes)} classes accept >1 description "
            f"(median group {sizes[len(sizes)//2]}, max {sizes[-1]}, {time.time()-t0:.0f}s)",
            flush=True,
        )
    steps_per_epoch = len(train_ds) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(1, args.epochs * steps_per_epoch)
    )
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
        for i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x = augment(x, gen)
            logits = model(x)
            if mask is None:
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            else:
                # set-target CE: -log sum_{j in group(y)} p(j)
                logp = F.log_softmax(logits, dim=-1)
                sel = mask[y]
                loss = -torch.logsumexp(logp.masked_fill(~sel, float("-inf")), dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * y.numel()
            total += y.numel()
            correct += (logits.argmax(-1) == y).sum().item()
            if (i + 1) % 200 == 0:
                print(f"  e{epoch} {i+1}/{steps_per_epoch} loss {run/total:.4f} acc {correct/total:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        print(f"epoch {epoch}: loss {run/total:.4f} train acc {correct/total:.4f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save({"state_dict": model.state_dict(), "labels": classes, "size": meta["size"]}, args.out)

    # ── held-out evaluation ─────────────────────────────────────────
    model.eval()
    ho_loader = DataLoader(ho_ds, batch_size=1024, shuffle=False, num_workers=2)
    leaf_ok = 0
    preds: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in ho_loader:
            p = model(x.to(device)).argmax(-1).cpu().numpy()
            preds.append(p)
            all_y.append(y.numpy())
    pred = np.concatenate(preds)
    true = np.concatenate(all_y)
    gid = np.load(crops / f"{args.holdout}.glyph.npy", mmap_mode="r")[: len(pred)]

    if mask is not None:
        leaf_ok = int(mask.cpu().numpy()[true, pred].sum())
        ok_leaf = mask.cpu().numpy()[true, pred]
    else:
        leaf_ok = int((pred == true).sum())
        ok_leaf = pred == true

    n_leaf = len(pred)
    print(f"\nExtJ leaf accuracy: {leaf_ok / n_leaf:.4f}  ({n_leaf} crops)")

    # glyph-level: all crops of a glyph must be correct
    ok_per_glyph: dict[int, bool] = {}
    for ok, g in zip(ok_leaf, gid):
        ok_per_glyph[int(g)] = ok_per_glyph.get(int(g), True) and bool(ok)
    glyph_ok = sum(1 for v in ok_per_glyph.values() if v)
    n_glyph = max(1, len(ho_meta["glyphs"]))
    print(f"ExtJ glyph accuracy (all leaves correct): {glyph_ok / n_glyph:.4f}  ({n_glyph} glyphs)")

    out = {
        "classes": len(classes),
        "train_crops": len(train_ds),
        "extj_crops": n_leaf,
        "extj_glyphs": n_glyph,
        "leaf_acc": round(leaf_ok / n_leaf, 4),
        "glyph_acc": round(glyph_ok / n_glyph, 4),
        "equiv": bool(args.equiv),
        "epochs": args.epochs,
        "limit": args.limit,
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
