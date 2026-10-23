"""
Data preparation guide for the IDS OCR model.

This script generates the training data:
  1. Renders CJK characters as grayscale images using font files.
  2. Resolves each character to its lv0 stroke-level IDS.
  3. Saves image + label pairs in the expected format.

Usage::

    python -m model.prepare_data --ids-path ids/ids_lv0.txt --font-dir ./fonts --out-dir ./data
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids
from idsparser.parser import _node_to_tree_str


def build_labels(db, max_chars: int = 0) -> list[tuple[str, str]]:
    """Build (unicode_char, resolved_ids_string) pairs from the lv0 DB.

    Each database key (``char`` + variant suffix) is resolved independently:
    mixing all variants of a character into one bucket and picking the
    shortest string silently attached one variant's decomposition to another.
    """
    pairs: list[tuple[str, str]] = []
    seen_chars: set[str] = set()
    for key in sorted(db._data):
        char = key
        while len(char) > 1 and char[-1].isascii():
            char = char[:-1]
        if char in seen_chars:
            continue
        resolved = db.resolve(key)
        if not resolved:
            continue
        best = min({_node_to_tree_str(t) for t in resolved}, key=len)
        seen_chars.add(char)
        pairs.append((char, best))
        if max_chars and len(pairs) >= max_chars:
            break
    return pairs


def render_images(
    pairs: list[tuple[str, str]],
    font_paths: list[Path],
    image_size: int = 128,
    out_dir: Path = Path("./data"),
) -> None:
    """Render CJK characters to grayscale images using Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    labels: list[dict] = []
    seen_chars: set[str] = set()

    for char, ids_str in pairs:
        if char in seen_chars:
            continue
        seen_chars.add(char)

        for font_path in font_paths:
            try:
                font = ImageFont.truetype(str(font_path), size=int(image_size * 0.85))
            except Exception:
                continue

            img = Image.new("L", (image_size, image_size), color=255)
            draw = ImageDraw.Draw(img)

            # Centre the character
            bbox = draw.textbbox((0, 0), char, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            x = (image_size - tw) / 2 - bbox[0]
            y = (image_size - th) / 2 - bbox[1]
            draw.text((x, y), char, fill=0, font=font)

            # Save
            fname = f"{font_path.stem}_{ord(char):04X}.png"
            img.save(img_dir / fname)

            labels.append({"file": fname, "char": char, "ids": ids_str})

    # Write labels file
    label_path = out_dir / "labels.jsonl"
    with open(label_path, "w", encoding="utf-8") as f:
        for entry in labels:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Rendered {len(labels)} images → {img_dir}")
    print(f"Labels      → {label_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ids-path", default="ids/ids_lv0.txt", help="Path to lv0 IDS file")
    parser.add_argument("--font-dir", default="./fonts", help="Directory with .ttf/.otf font files")
    parser.add_argument("--out-dir", default="./data", help="Output directory")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-chars", type=int, default=0, help="Limit characters (0 = all)")
    parser.add_argument("--font-name", default=None, help="Single font name to use (e.g. SimSun)")
    args = parser.parse_args()

    # Load IDS DB
    print(f"Loading IDS DB from {args.ids_path} ...")
    db = load_ids(args.ids_path)
    pairs = build_labels(db, max_chars=args.max_chars)
    print(f"Built {len(pairs)} character→IDS pairs")

    # Collect font files
    font_dir = Path(args.font_dir)
    if args.font_name:
        font_paths = list(font_dir.glob(f"**/{args.font_name}*"))
    else:
        font_paths = list(font_dir.glob("**/*.ttf")) + list(font_dir.glob("**/*.otf"))
    print(f"Found {len(font_paths)} font(s)")

    render_images(pairs, font_paths, image_size=args.image_size, out_dir=Path(args.out_dir))


if __name__ == "__main__":
    main()
