"""Add global context to the component crops: box coordinates + the whole glyph.

A tight crop of a single stroke (一 vs 丨, 丿 vs 丶) is ambiguous on its own —
what disambiguates it is WHERE it sits in the glyph.  Two extra tensors make
that available to the classifier:

``<tag>.boxes.npy``      (N, 4) float32, the component box in [0,1] glyph space
``<tag>.glyphimgs.npy``  (G, S, S) uint8, one image per unique glyph

Derived from files that already exist, so no re-extraction of the crops.

Usage::

    python -m tools.precompute_ctx --crops temp/crops_bal72 --tag train_72
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids2img.layout import compute_frames
from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, IDSParseError, parse_node

GRID = 200.0


def leaf_units(ids: str) -> list[str]:
    out: list[str] = []

    def walk(n):
        if isinstance(n, IDSLeaf):
            out.append(n.char)
        elif isinstance(n, IDSComposite):
            for c in n.children:
                walk(c)
        elif isinstance(n, IDSPrimitive):
            out.append(f"#({n.params})")

    walk(parse_node(ids))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="temp/crops_bal72")
    ap.add_argument("--tag", default="train_72")
    ap.add_argument("--size", type=int, default=72)
    ap.add_argument("--img-dir", default="data_codecharts/images")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    crops = Path(args.crops)
    meta = json.loads((crops / f"{args.tag}.json").read_text(encoding="utf-8"))
    classes = set(meta["classes"])
    glyphs = meta["glyphs"]
    gid = np.load(crops / f"{args.tag}.glyph.npy", mmap_mode="r")
    n = gid.shape[0]

    # Walk the same order the extraction used: per glyph, leaves in DFS order,
    # keeping only units that are in the class list.
    boxes = np.zeros((n, 4), dtype=np.float32)
    i = 0
    for gi, g in enumerate(tqdm(glyphs, desc="boxes", leave=False)):
        try:
            units = leaf_units(g["ids"])
            frames = compute_frames(g["ids"])
        except (IDSParseError, KeyError, ValueError):
            continue
        if len(units) != len(frames):
            continue
        for unit, fr in zip(units, frames):
            if unit not in classes:
                continue
            if i >= n:
                break
            boxes[i] = (
                fr["x"] / GRID,
                fr["y"] / GRID,
                fr["w"] / GRID,
                fr["h"] / GRID,
            )
            i += 1
    if i != n:
        raise SystemExit(f"box count mismatch: reconstructed {i}, memmap has {n}")
    np.save(crops / f"{args.tag}.boxes.npy", boxes)
    print(f"boxes {boxes.shape} -> {crops / (args.tag + '.boxes.npy')}")

    # One image per unique glyph.
    img_dir = Path(args.img_dir)
    S = args.size
    imgs = np.empty((len(glyphs), S, S), dtype=np.uint8)
    for gi, g in enumerate(tqdm(glyphs, desc="glyph images", leave=False)):
        img = Image.open(img_dir / g["file"]).convert("L").resize((S, S), Image.BILINEAR)
        imgs[gi] = np.asarray(img, dtype=np.uint8)
    np.save(crops / f"{args.tag}.glyphimgs.npy", imgs)
    print(f"glyph images {imgs.shape} -> {crops / (args.tag + '.glyphimgs.npy')}")

    # Sanity: every crop must belong to a glyph whose image we just stored.
    assert int(gid.max()) < len(glyphs), "glyph index out of range"


if __name__ == "__main__":
    main()
