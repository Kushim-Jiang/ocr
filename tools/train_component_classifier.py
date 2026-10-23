"""Train a component classifier on crops derived from the IDS layout.

This validates the architecture proposed for zero-shot recognition:

    image -> (IDS structure, leaf boxes) -> classify each leaf -> IDS

The component classes are closed and fully seen in training, so characters that
were never trained on (CJK Ext J) are still expressible.

Ground-truth leaf boxes come from ``ids2img.layout.compute_frames`` applied to
the (already canonicalised, component-level) training labels, so no extra
annotation is needed.  This script deliberately uses the *oracle* structure at
evaluation time: it measures the ceiling of the component-recognition stage,
which is the part that must work for unseen characters.

Usage::

    python -m tools.train_component_classifier --epochs 8 --max-glyphs 40000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ids2img.layout import compute_frames
from idsparser.parser import IDSLeaf, IDSComposite, IDSParseError, parse_node

EXTJ = (0x323B0, 0x3347F)
GRID = 200.0  # compute_frames uses a 200x200 coordinate grid


def is_extj(ch: str) -> bool:
    return EXTJ[0] <= ord(ch) <= EXTJ[1]


def leaf_labels(ids: str) -> list[str]:
    """Leaf units of an IDS string in left-to-right order (what frames returns)."""
    node = parse_node(ids)
    out: list[str] = []

    def walk(n):
        if isinstance(n, IDSLeaf):
            out.append(n.char)
        elif isinstance(n, IDSComposite):
            for c in n.children:
                walk(c)
        else:
            out.append(f"#{n.params}")

    walk(node)
    return out


class CropDataset(Dataset):
    """One sample = one component crop from a glyph, box given by the IDS layout."""

    def __init__(
        self,
        items: list[tuple[str, int, int, tuple[float, float, float, float]]],
        img_dir: Path,
        size: int = 40,
        train: bool = False,
    ):
        self.items = items
        self.img_dir = img_dir
        self.size = size
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def _augment(self, crop: Image.Image) -> Image.Image:
        """Random affine jitter — components are seen in many shapes and sizes."""
        import random

        from torchvision import transforms as T

        if not hasattr(self, "_tf"):
            self._tf = T.Compose(
                [
                    T.RandomAffine(
                        degrees=random.choice([0, 0, 8]),
                        translate=(0.06, 0.06),
                        scale=(0.9, 1.1),
                        shear=random.choice([0, 0, 6]),
                        fill=255,
                    )
                ]
            )
        return self._tf(crop)

    def __getitem__(self, idx: int):
        file, _leaf_idx, label, (x, y, w, h) = self.items[idx]
        img = Image.open(self.img_dir / file).convert("L")
        scale = img.width / GRID
        pad = 0.08 * max(w, h)  # keep a little context around the component
        left = max(0.0, (x - pad) * scale)
        top = max(0.0, (y - pad) * scale)
        right = min(float(img.width), (x + w + pad) * scale)
        bottom = min(float(img.height), (y + h + pad) * scale)
        crop = img.crop((int(left), int(top), int(max(right, left + 1)), int(max(bottom, top + 1))))
        crop = crop.resize((self.size, self.size), Image.BILINEAR)
        if self.train:
            crop = self._augment(crop)
        t = torch.frombuffer(bytearray(crop.tobytes()), dtype=torch.uint8).float().view(self.size, self.size)
        return (t / 127.5 - 1.0).unsqueeze(0), label


class ComponentCNN(nn.Module):
    def __init__(self, n_classes: int, dim: int = 128):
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

        self.net = nn.Sequential(block(1, 32), block(32, 64), block(64, dim))
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.net(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


def build_items(rows: list[dict], img_dir: Path, keep_chars: set[str] | None, label_id: dict[str, int] | None = None):
    """Turn glyph rows into (file, leaf_idx, label, box) samples.

    Pass *label_id* to reuse an existing class map; without it a fresh map is
    built from these rows, which would renumber the classes.
    """
    items = []
    labels: list[str] = []
    if label_id is None:
        label_id = {}
    skipped = 0
    for e in rows:
        try:
            units = leaf_labels(e["ids"])
            frames = compute_frames(e["ids"])
        except (IDSParseError, KeyError, ValueError):
            skipped += 1
            continue
        if len(units) != len(frames):
            skipped += 1
            continue
        for i, (unit, fr) in enumerate(zip(units, frames)):
            if keep_chars is not None and unit not in keep_chars:
                continue
            if unit not in label_id:
                label_id[unit] = len(label_id)
                labels.append(unit)
            items.append((e["file"], i, label_id[unit], (fr["x"], fr["y"], fr["w"], fr["h"])))
    return items, labels, label_id, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--train-labels", default="labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--size", type=int, default=40)
    ap.add_argument("--max-glyphs", type=int, default=0, help="0 = all training glyphs")
    ap.add_argument("--max-holdout-glyphs", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/component_cnn.pt")
    ap.add_argument("--eval-only", action="store_true", help="Load --out and only evaluate")
    ap.add_argument("--dump-crops", type=int, default=0, help="Write N sample crops to temp/crops for inspection")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    root = Path(args.data_root)
    img_dir = root / "images"
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    rows = [json.loads(ln) for ln in (root / args.train_labels).read_text(encoding="utf-8").splitlines() if ln]
    rows = [e for e in rows if not is_extj(e["composed"])]
    random.Random(args.seed).shuffle(rows)
    if args.max_glyphs:
        rows = rows[: args.max_glyphs]

    train_items, labels, label_id, skipped = build_items(rows, img_dir, None)
    print(f"train glyphs {len(rows)}  crops {len(train_items)}  classes {len(labels)}  skipped {skipped}")

    hold_rows = [
        json.loads(ln) for ln in (root / args.holdout_labels).read_text(encoding="utf-8").splitlines() if ln
    ]
    if args.max_holdout_glyphs:
        hold_rows = hold_rows[: args.max_holdout_glyphs]
    hold_items, hold_labels, hold_id, hold_skipped = build_items(
        hold_rows, img_dir, set(labels), label_id
    )
    print(f"holdout glyphs {len(hold_rows)}  crops {len(hold_items)}  skipped {hold_skipped}")
    # Components missing from the training vocabulary cannot be predicted, so
    # report how much of Ext J that actually excludes.
    total_hold_leaves = sum(
        1 for e in hold_rows for _ in leaf_labels(e["ids"]) if True
    ) if hold_rows else 0
    print(f"holdout leaves kept {len(hold_items)} / {total_hold_leaves} "
          f"({100*len(hold_items)/max(1,total_hold_leaves):.2f}% covered by the training component set)")

    n_classes = len(labels)
    model = ComponentCNN(n_classes).cuda() if torch.cuda.is_available() else ComponentCNN(n_classes)
    if args.eval_only:
        ck = torch.load(args.out, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        ck_labels = ck["labels"]
        ck_map = {u: i for i, u in enumerate(ck_labels)}
        hold_items, _, _, _ = build_items(hold_rows, img_dir, set(ck_labels), ck_map)
        print(f"loaded {args.out} ({len(ck_labels)} classes)")
        return _evaluate(model, hold_items, img_dir, args, len(ck_labels))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(train_items) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps))

    loader = DataLoader(
        CropDataset(train_items, img_dir, args.size, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        persistent_workers=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = correct = 0
        pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False)
        for x, y in pbar:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += y.numel()
            correct += (logits.argmax(-1) == y).sum().item()
            pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{correct / total:.3f}")
        print(f"epoch {epoch}: train crop acc {correct / total:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "labels": labels, "size": args.size}, args.out)
    print(f"saved {args.out}")
    _evaluate(model, hold_items, img_dir, args, n_classes, len(train_items))


def _evaluate(model, hold_items, img_dir, args, n_classes: int = 0, n_train: int = 0) -> None:
    model.eval()
    hold_loader = DataLoader(
        CropDataset(hold_items, img_dir, args.size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )
    preds: list[int] = []
    with torch.no_grad():
        for x, _y in tqdm(hold_loader, desc="holdout", leave=False):
            if torch.cuda.is_available():
                x = x.cuda()
            preds.extend(model(x).argmax(-1).cpu().tolist())

    leaf_ok = sum(1 for (item, p) in zip(hold_items, preds) if p == item[2])
    print(f"\nExtJ leaf accuracy (oracle structure): {leaf_ok / max(1, len(hold_items)):.4f} ({len(hold_items)} leaves)")

    # per-glyph: every leaf must be right for the IDS string to come out correct
    by_file: dict[str, list[bool]] = {}
    for item, p in zip(hold_items, preds):
        by_file.setdefault(item[0], []).append(p == item[2])
    glyph_ok = sum(1 for v in by_file.values() if all(v))
    print(
        f"ExtJ glyph accuracy (oracle structure, all leaves correct): "
        f"{glyph_ok / max(1, len(by_file)):.4f} ({len(by_file)} glyphs)"
    )

    json_out = Path(args.out).with_suffix(".json")
    json_out.write_text(
        json.dumps(
            {
                "classes": n_classes,
                "train_crops": n_train,
                "extj_leaves": len(hold_items),
                "extj_leaf_acc": round(leaf_ok / max(1, len(hold_items)), 4),
                "extj_glyph_acc": round(glyph_ok / max(1, len(by_file)), 4),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
