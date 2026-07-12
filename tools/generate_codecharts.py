#!/usr/bin/env python3
"""Generate code charts data from temp/17.0.0.txt.

For each entry (char_source \t SVG_path):
  1. Renders the SVG path as a white-background black-text 128×128 PNG image.
  2. Looks up the lv0 IDS for the character, with fallback:
     - First try the specific variant suffix (e.g. T, H, J…)
     - Then try * (base form)
     - Then try . (dot/default variant)

Output:
  data_codecharts/images/          — 128×128 PNG images
  data_codecharts/codecharts_lv0.txt  — lv0-style IDS data
"""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import cairosvg
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids
from idsparser.parser import _node_to_tree_str

# ── Config ─────────────────────────────────────────────────────────────
DATA_FILE = Path("temp/17.0.0.txt")
OUT_DIR = Path("data_codecharts")
IMAGE_SIZE = 128
PAD = 4  # padding around glyph in SVG viewBox
STATE_FILE = OUT_DIR / "_progress.json"  # resume state

# ── Variant → suffix mapping ──────────────────────────────────────────
# _G → suffix '.' (dot), all others map to their own letter
VARIANT_TO_SUFFIX = {
    "G": ".",
}
# Fallback order: specific suffix → * → .
FALLBACK_SUFFIXES = ["*", "."]


def get_ids_tree(db, char: str, variant: str) -> str | None:
    """Get the resolved lv0 IDS tree string for *char* with given *variant*.

    Uses ``db.resolve()`` so all sub-components are fully resolved down to
    stroke primitives (``#(H)``, ``#(S)``, …), matching the format used
    by ``data_fonts/labels.jsonl``.

    Lookup order:
      1. char + variant_suffix (e.g. 一T, 一H)
      2. char + '*' (base form)
      3. char + '.' (default variant)
    """
    suffix = VARIANT_TO_SUFFIX.get(variant, variant)

    # 1. Try specific suffix
    key = char + suffix
    trees = db.resolve(key)
    if trees:
        best = min(trees, key=lambda t: len(_node_to_tree_str(t)))
        return _node_to_tree_str(best).replace(" ", "").replace("\t", "")

    # 2. Try fallbacks
    for fb in FALLBACK_SUFFIXES:
        key = char + fb
        trees = db.resolve(key)
        if trees:
            best = min(trees, key=lambda t: len(_node_to_tree_str(t)))
            return _node_to_tree_str(best).replace(" ", "").replace("\t", "")

    return None


def parse_char_source(src: str) -> tuple[str, str]:
    """Parse '一_G' → ('一', 'G')"""
    if "_" in src:
        char, variant = src.rsplit("_", 1)
    else:
        char, variant = src, ""
    return char, variant


def svg_path_to_image(svg_path_data: str, size: int = IMAGE_SIZE) -> Image.Image:
    """Convert SVG path *d* string into a white-bg grayscale image.

    Parses the path data, computes bounding box, scales+centres
    into *size*×*size*.
    """
    # Determine bounding box from path data
    coords = re.findall(r"[-+]?\d+\.?\d*", svg_path_data)
    nums = [float(c) for c in coords]
    if not nums:
        return Image.new("L", (size, size), color=255)

    xs = nums[0::2]
    ys = nums[1::2]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # Add padding
    glyph_w = max_x - min_x
    glyph_h = max_y - min_y
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    half = max(glyph_w, glyph_h) / 2 + PAD
    viewbox = f"{cx - half} {cy - half} {half * 2} {half * 2}"

    svg_template = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{size}" height="{size}"
     viewBox="{viewbox}">
  <rect width="100%" height="100%" fill="white"/>
  <path d="{svg_path_data}" fill="black"/>
</svg>"""

    png_data = cairosvg.svg2png(bytestring=svg_template.encode("utf-8"), output_width=size, output_height=size)
    img = Image.open(io.BytesIO(png_data))
    # cairosvg 返回 RGBA 透明背景，需要合成到白色背景上
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("L")


def main():
    # Load IDS database
    print("Loading IDS lv0 database ...")
    db = load_ids("ids/ids_lv0.txt")
    print(f"  {len(db)} entries loaded")

    # Create output directories
    img_dir = OUT_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Read data file
    print("Reading data file ...")
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"  {len(lines)} lines")

    # Process
    rendered = []  # (filename, char, variant, ids_tree)
    id_entries: dict[str, list[str]] = {}  # char → [ids_tree strings]

    for line in tqdm(lines, desc="Generating"):
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue

        char_source, svg_path = parts
        char, variant = parse_char_source(char_source)

        # ── Render image ──
        try:
            img = svg_path_to_image(svg_path)
            fname = f"{char_source}.png"
            img.save(str(img_dir / fname))
        except Exception as e:
            tqdm.write(f"  Failed to render {char_source}: {e}")
            continue

        # ── Look up IDS ──
        ids_tree = get_ids_tree(db, char, variant)
        if ids_tree is None:
            # No IDS data — still save image but skip from lv0
            rendered.append((fname, char, variant, None))
            continue

        rendered.append((fname, char, variant, ids_tree))
        if ids_tree not in id_entries.setdefault(char, []):
            id_entries[char].append(ids_tree)

    # ── Write lv0 data ──
    lv0_path = OUT_DIR / "codecharts_lv0.txt"
    with open(lv0_path, "w", encoding="utf-8") as f:
        for char in sorted(id_entries):
            trees = id_entries[char]
            line = char + "\t" + "\t".join(trees)
            f.write(line + "\n")

    # ── Write labels.jsonl (same format as data_fonts/) ──
    labels_path = OUT_DIR / "labels.jsonl"
    with open(labels_path, "w", encoding="utf-8") as f:
        for fname, char, variant, ids_tree in rendered:
            if ids_tree is None:
                continue
            entry = {"file": fname, "ids": ids_tree, "composed": char}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nDone!")
    print(f"  Images → {img_dir}/ ({len(rendered)} files)")
    print(f"  LV0    → {lv0_path} ({len(id_entries)} chars)")
    print(f"  Labels → {labels_path} ({sum(1 for r in rendered if r[3] is not None)} entries)")


if __name__ == "__main__":
    main()
