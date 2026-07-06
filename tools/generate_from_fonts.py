"""
Generate training data from font files.

For each font, walks the cmap, renders each supported CJK character as
a white-on-black image, and writes the IDS label from lv0 data.

Usage::

    python tools/generate_from_fonts.py --out-dir data/train_fonts
    python tools/generate_from_fonts.py --out-dir data/train_fonts --max-per-font 2000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont

from idsparser.parser import load_ids, _node_to_tree_str

# ── Variant selection ─────────────────────────────────────────────────

# Font subdirectory → IDS suffix preference (tried in order)
_VARIANT_MAP: dict[str, list[str]] = {
    "j": ["J", "*", "."],  # Japanese fonts → (J) variant
    "t": ["T", "*", "."],  # Traditional fonts → (T) variant
}


def _get_suffixes(font_rel_path: str) -> list[str]:
    """Determine which IDS variant suffixes to try for a given font path."""
    parts = font_rel_path.replace("\\", "/").split("/")
    for p in parts:
        if p in _VARIANT_MAP:
            return _VARIANT_MAP[p]
    return [".", "*"]  # default


def _resolve_ids(db, char: str, suffixes: list[str]) -> str | None:
    """Resolve *char* to a primitive IDS string using the best available variant."""
    for suffix in suffixes:
        key = char + suffix
        trees = db.resolve(key)
        if trees:
            # Pick the shortest resolved tree, strip whitespace
            best = min(trees, key=lambda t: len(_node_to_tree_str(t)))
            return _node_to_tree_str(best).replace(" ", "").replace("\t", "")
    return None


# ── Font discovery ────────────────────────────────────────────────────


def _find_fonts(root: Path) -> list[tuple[str, Path]]:
    """Return (relative_path, absolute_path) for all font files."""
    exts = {".ttf", ".ttc", ".otf"}
    fonts: list[tuple[str, Path]] = []
    for f in root.rglob("*"):
        if f.suffix.lower() in exts:
            rel = f.relative_to(root).as_posix()
            fonts.append((rel, f))
    fonts.sort(key=lambda x: x[0])
    return fonts


# ── Rendering ─────────────────────────────────────────────────────────


# ── Font cmap cache ──────────────────────────────────────────────────


def _load_cmap(font_path: Path) -> set[int] | None:
    """Load the cmap (set of supported codepoints) from a font file."""
    try:
        from fontTools.ttLib import TTFont

        tt = TTFont(str(font_path), fontNumber=0)
        cmap_table = tt.getBestCmap()
        tt.close()
        return set(cmap_table.keys()) if cmap_table else None
    except Exception:
        return None


_CMAP_CACHE: dict[str, set[int]] = {}


def _get_cmap(font_path: Path) -> set[int]:
    """Get cmap for a font, cached."""
    key = str(font_path)
    if key not in _CMAP_CACHE:
        cmap = _load_cmap(font_path)
        _CMAP_CACHE[key] = cmap or set()
    return _CMAP_CACHE[key]


def _render_glyph(font_path: Path, char: str, image_size: int = 128) -> Image.Image | None:
    """Render a single CJK character from a font as a black-on-white image."""
    try:
        font = ImageFont.truetype(str(font_path), size=image_size)
    except Exception:
        return None

    # Create image and draw
    img = Image.new("L", (image_size, image_size), color=255)
    draw = ImageDraw.Draw(img)

    bbox = font.getbbox(char)
    if bbox is None or (bbox[2] - bbox[0] <= 0) or (bbox[3] - bbox[1] <= 0):
        return None

    gw = bbox[2] - bbox[0]
    gh = bbox[3] - bbox[1]
    ox = (image_size - gw) // 2 - bbox[0]
    oy = (image_size - gh) // 2 - bbox[1]
    draw.text((ox, oy), char, fill=0, font=font)

    return img


# ── Main ──────────────────────────────────────────────────────────────


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate training data from fonts")
    parser.add_argument("--fonts-root", default="temp/fonts")
    parser.add_argument("--ids-path", default="ids/ids_lv0.txt")
    parser.add_argument("--out-dir", default="data_fonts")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-per-font", type=int, default=0, help="0 = all")
    parser.add_argument("--max-total", type=int, default=0, help="0 = unlimited")
    args = parser.parse_args()

    fonts_root = Path(args.fonts_root)
    out_dir = Path(args.out_dir)
    img_root = out_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    # Load IDS database
    print("Loading IDS database ...")
    db = load_ids(args.ids_path)
    chars_in_db: set[str] = {key[0] for key in db._data if key}
    print(f"  {len(chars_in_db)} characters in DB")

    # Discover fonts
    fonts = _find_fonts(fonts_root)
    print(f"Found {len(fonts)} fonts")

    total_saved = 0
    samples: list[dict] = []
    letter_id = 0

    for rel_path, abs_path in fonts:
        if args.max_total > 0 and total_saved >= args.max_total:
            break

        suffixes = _get_suffixes(rel_path)
        # Use font name as subdirectory (sanitized)
        font_dir_name = rel_path.replace("/", "_").replace("\\", "_").rsplit(".", 1)[0]
        font_img_dir = img_root / font_dir_name
        font_img_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n  Font: {rel_path}  [{', '.join(suffixes)}]")

        # Get cmap intersection with DB chars
        import random

        cmap = _get_cmap(abs_path)
        available = [chr(cp) for cp in cmap if chr(cp) in chars_in_db and _resolve_ids(db, chr(cp), suffixes)]
        random.shuffle(available)

        limit = args.max_per_font if args.max_per_font > 0 else len(available)
        chosen = available[:limit]

        if not chosen:
            print("    SKIP: no characters in DB that font supports")
            continue

        try:
            ImageFont.truetype(str(abs_path), size=args.image_size)
        except Exception as e:
            print(f"    SKIP: cannot load ({e})")
            continue

        saved = 0
        for char in tqdm(chosen, desc=f"    {font_dir_name}", leave=False):
            if args.max_total > 0 and total_saved >= args.max_total:
                break
            try:
                img = _render_glyph(abs_path, char, args.image_size)
                if img is None:
                    continue
                fname = f"font_{letter_id:07d}.png"
                img.save(str(font_img_dir / fname))
                ids_str = _resolve_ids(db, char, suffixes)
                samples.append({"file": f"{font_dir_name}/{fname}", "ids": ids_str, "composed": char})
                saved += 1
                total_saved += 1
                letter_id += 1
            except Exception:
                continue

        print(f"    Saved {saved} glyphs")

    # Write labels
    fp = out_dir / "labels.jsonl"
    with open(fp, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"\nTotal: {total_saved} glyphs -> {fp}")
    print(f"Images -> {img_root}")


if __name__ == "__main__":
    main()
