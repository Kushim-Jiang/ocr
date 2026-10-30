"""How much of the Ext J error is *impossible*, rather than unlearned?

Before promising any ceiling it has to be measured, and there are two independent
kinds:

**Data ceiling.** If two different Ext J characters render to images that are
visually indistinguishable and their IDS differ, no deterministic model can get
both right.  This finds such pairs by comparing every pair of the 4,405 holdout
images at 16x16 after normalisation, and reports the pairs above a similarity
threshold whose gold strings are not glyph-equivalent.

**Search ceiling.** Even a perfect reranker can only choose among the candidates
the decoder produced.  That number is measured by ``tools/eval_all.py``
(``beam4_*`` columns): it bounds every decoder-side idea, including reranking and
beam tricks, so it is the ceiling for "same model, better choice".

What is *not* measured here, and matters: whether the label is derivable from the
image at all.  A 128 px render cannot distinguish every pair of CJK characters
that differ by a sub-pixel stroke, and no analysis of the files can settle that --
only an oracle reading the label.  The reported pairs are a lower bound on
ambiguity, not the full count.

Usage::

    python -m tools.extj_ceiling --threshold 0.99
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.target_set import same_glyph


def load_vectors(img_dir: Path, rows: list[dict], side: int) -> np.ndarray:
    """``n x side*side`` normalised thumbnails, one row per glyph image."""
    out = np.zeros((len(rows), side * side), dtype=np.float32)
    for i, r in enumerate(rows):
        img = Image.open(img_dir / r["file"]).convert("L").resize((side, side), Image.BILINEAR)
        v = np.asarray(img, dtype=np.float32).ravel()
        v = v - v.mean()
        n = np.linalg.norm(v)
        out[i] = v / n if n > 1e-6 else v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_hi")
    ap.add_argument("--labels", default="labels_extj.jsonl")
    ap.add_argument("--side", type=int, default=16, help="thumbnail side for the comparison")
    ap.add_argument("--threshold", type=float, default=0.99,
                    help="cosine similarity above which two images count as indistinguishable")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--show", type=int, default=12)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = Path(args.data_root)
    rows = [
        json.loads(line)
        for line in (root / args.labels).read_text(encoding="utf-8").splitlines()
        if line
    ]
    print(f"{len(rows)} holdout images, comparing {args.side}x{args.side} normalised thumbnails")

    v = load_vectors(root / "images", rows, args.side)
    n = len(rows)
    sims: list[tuple[float, int, int]] = []
    for start in range(0, n, args.chunk):
        block = v[start : start + args.chunk] @ v.T
        for bi in range(block.shape[0]):
            rows_ = np.where(block[bi] >= args.threshold)[0]
            for j in rows_:
                i = start + bi
                if j <= i:
                    continue
                sims.append((float(block[bi, j]), i, int(j)))

    print(f"pairs with cosine >= {args.threshold}: {len(sims)}")
    conflicts = []
    for sim, i, j in sims:
        a, b = rows[i], rows[j]
        if a["composed"] == b["composed"]:
            continue
        if same_glyph(a["ids"], b["ids"]):
            continue
        conflicts.append((sim, a, b))

    print(f"of those, different characters with non-equivalent IDS: {len(conflicts)}")
    if conflicts:
        print("\n  <- these are a hard ceiling: the images are indistinguishable at "
              f"{args.side}x{args.side} and the labels disagree, so no deterministic model "
              "can label both correctly")
        for sim, a, b in sorted(conflicts, key=lambda x: -x[0])[: args.show]:
            print(f"  {sim:.5f}  {a['composed']} {a['file']} {a['ids'][:48]}")
            print(f"           {b['composed']} {b['file']} {b['ids'][:48]}")

    same_char = sum(1 for sim, i, j in sims if rows[i]["composed"] == rows[j]["composed"])
    print(f"\nindistinguishable pairs that are the *same* character: {same_char} "
          "(harmless: one label suffices)")
    print("\nNote: this is a lower bound on ambiguity.  128 px cannot separate every pair of")
    print("characters that differ by a sub-pixel stroke, and nothing in the files can tell us")
    print("how many of those exist -- that needs an oracle, not a diff.")


if __name__ == "__main__":
    main()
