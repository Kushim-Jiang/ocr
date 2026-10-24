"""Can the image gallery re-rank the classifier's top-K leaf candidates?

Measured on held-out Ext J: the CNN's top-1 leaf accuracy is ~0.90 but top-5 is
~0.98, so ~8 points are sitting in the candidate set.  This checks whether a
gallery signal available at inference time can recover any of them.

Several scorers are compared on the SAME top-5 candidate set:

  cnn        : the classifier's own probability (baseline: always top-1)
  gallery    : similarity to the candidate's standalone glyph image
  gallery+nn : gallery score used only to break near-ties in the CNN score
  prior      : class frequency in the training crops (a cheap sanity prior)

Usage::

    python -m tools.rerank_test --crops temp/crops_bal72 --tag extj_72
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


def load_gray(path: Path, size: int) -> np.ndarray | None:
    from PIL import Image

    try:
        img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    except Exception:  # noqa: BLE001
        return None
    return np.asarray(img, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="temp/crops_bal72")
    ap.add_argument("--tag", default="extj_72")
    ap.add_argument("--train-tag", default="train_72")
    ap.add_argument("--ckpt", default="checkpoints/comp_cnn_72.pt")
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--limit", type=int, default=8000)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    crops = Path(args.crops)
    meta = json.loads((crops / f"{args.tag}.json").read_text(encoding="utf-8"))
    classes: list[str] = meta["classes"]
    size = meta["size"]
    n_cls = len(classes)

    x = np.load(crops / f"{args.tag}.npy", mmap_mode="r")[: args.limit]
    y = np.load(crops / f"{args.tag}.labels.npy", mmap_mode="r")[: args.limit]

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = ComponentCNN(n_cls, dim=ck.get("dim", 384), depth=ck.get("depth", 5), width=ck.get("width", 48))
    model.load_state_dict(ck["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    probs: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(x), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(x[s : s + 2048])).float().to(device)
            xb = xb.unsqueeze(1) / 127.5 - 1.0
            probs.append(torch.softmax(model(xb), -1).cpu().numpy())
    P = np.concatenate(probs)
    truth = np.asarray(y)

    top1 = (P.argmax(1) == truth).mean()
    order = np.argsort(-P, axis=1)[:, : args.topk]
    oracle = (order == truth[:, None]).any(1).mean()
    print(f"cnn top-1 {top1:.4f}   oracle top-{args.topk} {oracle:.4f}   (headroom {oracle - top1:+.4f})")

    # ── gallery templates ────────────────────────────────────────────
    img_dir = Path(args.data_root) / "images"
    gal = np.full((n_cls, size, size), 255, dtype=np.uint8)
    have = np.zeros(n_cls, dtype=bool)
    for ci, unit in enumerate(classes):
        ch = "" if unit.startswith("#(") else unit[0]
        if not ch:
            from tools.decompose_strokes import _CODE_TO_STROKE

            for tok in unit[2:-1].replace("-", " ").split():
                if tok in _CODE_TO_STROKE:
                    ch = _CODE_TO_STROKE[tok]
                    break
        if not ch:
            continue
        for cand in sorted(img_dir.glob(f"{ch}_*.png"))[:3]:
            a = load_gray(cand, size)
            if a is not None:
                gal[ci] = a
                have[ci] = True
                break
    print(f"gallery coverage {have.sum()}/{n_cls} classes")

    # ── class prior from the training crops ──────────────────────────
    ytr = np.load(crops / f"{args.train_tag}.labels.npy", mmap_mode="r")
    prior = np.bincount(np.asarray(ytr), minlength=n_cls).astype(np.float64)
    prior = (prior + 1) / (prior.sum() + n_cls)
    log_prior = np.log(prior)

    def gallery_scores(idx_block: np.ndarray, crops_block: np.ndarray) -> np.ndarray:
        """(B, K) similarity between each crop and each candidate's gallery image."""
        B, K = idx_block.shape
        cb = (255.0 - crops_block.astype(np.float32)) / 255.0
        cb /= np.maximum(cb.max(axis=(1, 2), keepdims=True), 1e-6)
        cb = cb.reshape(B, -1)
        cb /= np.maximum(np.linalg.norm(cb, axis=1, keepdims=True), 1e-6)
        cand = gal[idx_block].astype(np.float32)  # (B, K, H, W)
        cand = (255.0 - cand) / 255.0
        cand = cand.reshape(B, K, -1)
        cand /= np.maximum(np.linalg.norm(cand, axis=2, keepdims=True), 1e-6)
        return np.einsum("bk,bck->bc", cb, cand)

    n = len(x)
    res = {k: 0 for k in ("cnn", "gallery", "cnn+logprior", "gallery_tiebreak", "sum")}
    for s in range(0, n, 2048):
        idx = order[s : s + 2048]
        crop = np.asarray(x[s : s + 2048])
        gs = gallery_scores(idx, crop)
        cn = np.log(np.maximum(np.take_along_axis(P[s : s + 2048], idx, 1), 1e-9))
        lp = log_prior[idx]
        t = truth[s : s + 2048]

        res["cnn"] += int((idx[:, 0] == t).sum())
        res["gallery"] += int((idx[np.arange(len(idx)), gs.argmax(1)] == t).sum())
        res["cnn+logprior"] += int((idx[np.arange(len(idx)), (cn + lp).argmax(1)] == t).sum())
        # only let the gallery override when the CNN is nearly undecided
        margin = cn[:, 0] - cn[:, 1]
        tie = margin < 0.5
        pick_tie = gs.argmax(1)
        pick = np.where(tie, pick_tie, 0)
        res["gallery_tiebreak"] += int((idx[np.arange(len(idx)), pick] == t).sum())
        res["sum"] += int((idx[np.arange(len(idx)), (cn + gs).argmax(1)] == t).sum())

    print()
    for k, v in res.items():
        print(f"  {k:18s} {v / n:.4f}")


if __name__ == "__main__":
    main()
