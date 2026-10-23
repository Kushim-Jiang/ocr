"""Classify Ext J component crops by nearest-neighbour over the real image gallery.

No training: every component unit has standalone glyph images in the dataset,
so a crop is matched directly against those templates.  This is the "用图库"
baseline for the component stage — if it beats the CNN, the CNN's supervision
(heuristic boxes) is the limiting factor.

The crops being classified are the aligned ones, so this measures the ceiling
of the component stage with the structure given.

Usage::

    python -m tools.gallery_nn --crops temp/crops_al --tag extj
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_gray(path: Path, size: int) -> torch.Tensor | None:
    from PIL import Image

    try:
        img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    except Exception:  # noqa: BLE001
        return None
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).float().view(size, size)
    return (255.0 - t) / 255.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="temp/crops_al")
    ap.add_argument("--tag", default="extj")
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--max-templates", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    crops = Path(args.crops)
    meta = json.loads((crops / f"{args.tag}_56.json").read_text(encoding="utf-8"))
    classes: list[str] = meta["classes"]
    size = meta["size"]
    img_dir = Path(args.data_root) / "images"

    x = np.load(crops / f"{args.tag}_56.npy", mmap_mode="r")
    y = np.load(crops / f"{args.tag}_56.labels.npy", mmap_mode="r")
    n = x.shape[0]

    # gallery: standalone images of each component character (all variants)
    tpls: list[torch.Tensor] = []
    tpl_cls: list[int] = []
    for ci, unit in enumerate(classes):
        if unit.startswith("#("):
            continue
        ch = unit[0]
        got = 0
        for p in sorted(img_dir.glob(f"{ch}_*.png")):
            t = load_gray(p, size)
            if t is not None:
                tpls.append(t)
                tpl_cls.append(ci)
                got += 1
            if got >= args.max_templates:
                break
    print(f"crops {n}  classes {len(classes)}  gallery templates {len(tpls)}")
    T = torch.stack(tpls).to(args.device)
    T = T.reshape(len(tpls), -1)
    T = T / T.norm(dim=1, keepdim=True).clamp(min=1e-6)
    tpl_cls_t = torch.tensor(tpl_cls, device=args.device)

    correct = 0
    bs = 2048
    for s in range(0, n, bs):
        b = torch.from_numpy(np.ascontiguousarray(x[s : s + bs])).float().to(args.device) / 255.0
        b = (255.0 / 255.0) - b
        b = b.reshape(b.shape[0], -1)
        b = b / b.norm(dim=1, keepdim=True).clamp(min=1e-6)
        sim = b @ T.T  # (B, n_tpl)
        # max over templates of each class
        best = torch.full((b.shape[0], len(classes)), -2.0, device=args.device)
        best.scatter_reduce_(1, tpl_cls_t.unsqueeze(0).expand(b.shape[0], -1), sim, reduce="amax")
        pred = best.argmax(dim=1).cpu()
        gt = torch.from_numpy(np.ascontiguousarray(y[s : s + bs])).long()
        correct += int((pred == gt).sum())

    print(f"gallery NN leaf accuracy: {correct / n:.4f}  ({n} crops)")


if __name__ == "__main__":
    main()
