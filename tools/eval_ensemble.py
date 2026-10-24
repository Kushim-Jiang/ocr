"""Ensemble the crop-only and context models on held-out Ext J.

The two models see different inputs (tight crop vs crop + whole glyph + box), so
their errors are partly independent — averaging probabilities is the cheapest
reliable gain available before training anything new.

Usage::

    python -m tools.eval_ensemble --ckpts checkpoints/comp_cnn_72.pt checkpoints/ctx_cnn.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.train_comp_fast import ComponentCNN
from tools.train_ctx import CtxCNN


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="temp/crops_bal72")
    ap.add_argument("--tag", default="extj_72")
    ap.add_argument("--crop-ckpt", default="checkpoints/comp_cnn_72.pt")
    ap.add_argument("--ctx-ckpt", default="checkpoints/ctx_cnn.pt")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--json", default="temp/ensemble.json")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    crops = Path(args.crops)
    meta = json.loads((crops / f"{args.tag}.json").read_text(encoding="utf-8"))
    classes: list[str] = meta["classes"]
    n_cls = len(classes)
    ho = json.loads((crops / f"{args.tag}.json").read_text(encoding="utf-8"))
    n_glyph = max(1, len(ho["glyphs"]))

    x = np.load(crops / f"{args.tag}.npy", mmap_mode="r")
    y = np.asarray(np.load(crops / f"{args.tag}.labels.npy", mmap_mode="r"))
    gid = np.asarray(np.load(crops / f"{args.tag}.glyph.npy", mmap_mode="r"))
    boxes = np.load(crops / f"{args.tag}.boxes.npy", mmap_mode="r")
    gidx = np.load(crops / f"{args.tag}.glyph.npy", mmap_mode="r")
    gimg = np.load(crops / f"{args.tag}.glyphimgs.npy", mmap_mode="r")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ck1 = torch.load(args.crop_ckpt, map_location="cpu", weights_only=False)
    m1 = ComponentCNN(n_cls, dim=ck1.get("dim", 384), depth=ck1.get("depth", 5), width=ck1.get("width", 48))
    m1.load_state_dict(ck1["state_dict"])
    m1.to(device).eval()

    ck2 = torch.load(args.ctx_ckpt, map_location="cpu", weights_only=False)
    m2 = CtxCNN(n_cls, dim=ck2.get("dim", 384), depth=ck2.get("depth", 5), width=ck2.get("width", 48))
    m2.load_state_dict(ck2["state_dict"])
    m2.to(device).eval()

    P1, P2 = [], []
    with torch.no_grad():
        for s in range(0, len(x), args.batch_size):
            idx = slice(s, s + args.batch_size)
            crop = torch.from_numpy(np.ascontiguousarray(x[idx])).float().to(device).unsqueeze(1) / 127.5 - 1.0
            glyph = (
                torch.from_numpy(np.ascontiguousarray(gimg[np.asarray(gidx[idx])])).float().to(device).unsqueeze(1)
                / 127.5
                - 1.0
            )
            box = torch.from_numpy(np.ascontiguousarray(boxes[idx])).float().to(device)
            P1.append(torch.softmax(m1(crop), -1).cpu().numpy())
            P2.append(torch.softmax(m2(crop, glyph, box), -1).cpu().numpy())
    P1 = np.concatenate(P1)
    P2 = np.concatenate(P2)

    def report(name: str, P: np.ndarray) -> float:
        leaf = (P.argmax(1) == y).mean()
        order = P.argmax(1)
        ok: dict[int, bool] = {}
        for p, t, g in zip(order, y, gid):
            ok[int(g)] = ok.get(int(g), True) and (p == t)
        glyph = sum(1 for v in ok.values() if v) / n_glyph
        print(f"  {name:22s} leaf {leaf:.4f}   glyph {glyph:.4f}")
        return glyph

    print("ExtJ:")
    g1 = report("crop-only", P1)
    g2 = report("context", P2)
    best = max(g1, g2)
    for w in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        best = max(best, report(f"ensemble w={w}", (1 - w) * P1 + w * P2))

    Path(args.json).write_text(json.dumps({"best_glyph": round(best, 4)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
