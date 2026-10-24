"""Generate style-augmented part crops by rendering parts in many fonts.

Measured facts that motivate this:

* Ext J confusions are thin-stroke ones (撇 vs 点, 竖钩 vs 提), i.e. a style /
  stroke-shape problem, not a localisation problem (bucketing real crops by ink
  density moves leaf accuracy by only ~3 points).
* The codechart glyphs are Song-style: of the 54 fonts in ``temp/fonts``,
  STSONG.TTF reproduces them best (soft-IoU 0.598).

So extra *style* samples in a matching style are the thing to add, and a font
gives an unlimited supply for every component class.  Crops follow the same
convention as ``tools/align_crops`` (square window, part fills ~81%), so they
are interchangeable with the real crops.

Usage::

    python -m tools.gen_font_crops --per-class 800 --out-dir temp/crops_font
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.decompose_strokes import _CODE_TO_STROKE


def glyph_char(unit: str) -> str:
    if not unit.startswith("#("):
        return unit[0] if unit and not unit[0].isascii() else ""
    for tok in unit[2:-1].replace("-", " ").split():
        if tok in _CODE_TO_STROKE:
            return _CODE_TO_STROKE[tok]
    return ""


def render_part(ch: str, font_path: Path, size: int, fill: float, jitter: float, rng: random.Random):
    """Render one part centred in a size×size frame, occupying about *fill*."""
    font_px = max(8, int(size * fill))
    try:
        font = ImageFont.truetype(str(font_path), font_px)
    except Exception:  # noqa: BLE001
        return None
    img = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(img)
    try:
        bb = d.textbbox((0, 0), ch, font=font)
    except Exception:  # noqa: BLE001
        return None
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    if w < 3 or h < 3:
        return None
    dx = (size - w) / 2 - bb[0] + rng.uniform(-jitter, jitter) * size
    dy = (size - h) / 2 - bb[1] + rng.uniform(-jitter, jitter) * size
    d.text((dx, dy), ch, font=font, fill=0)
    return np.asarray(img, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="temp/crops_bal72/train_72.json")
    ap.add_argument("--fonts", default="temp/fonts")
    ap.add_argument("--out-dir", default="temp/crops_font")
    ap.add_argument("--size", type=int, default=72)
    ap.add_argument("--per-class", type=int, default=800)
    ap.add_argument("--jitter", type=float, default=0.05)
    ap.add_argument("--min-fill", type=float, default=0.70)
    ap.add_argument("--max-fill", type=float, default=0.92)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    classes: list[str] = json.loads(Path(args.classes).read_text(encoding="utf-8"))["classes"]
    fonts = sorted(
        p for p in Path(args.fonts).iterdir() if p.suffix.lower() in (".ttf", ".otf", ".ttc")
    )
    # Prefer the Song-style faces, they dominate the test distribution.
    fonts.sort(key=lambda p: (0 if "SONG" in p.name.upper() or "宋" in p.name else 1, p.name))
    print(f"{len(classes)} classes, {len(fonts)} fonts")

    rng = random.Random(args.seed)
    S = args.size
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"train_{S}"
    n = len(classes) * args.per_class

    arr = np.lib.format.open_memmap(out_dir / f"{tag}.npy", mode="w+", dtype=np.uint8, shape=(n, S, S))
    lab = np.lib.format.open_memmap(out_dir / f"{tag}.labels.npy", mode="w+", dtype=np.int32, shape=(n,))
    gid = np.lib.format.open_memmap(out_dir / f"{tag}.glyph.npy", mode="w+", dtype=np.int32, shape=(n,))
    boxes = np.lib.format.open_memmap(out_dir / f"{tag}.boxes.npy", mode="w+", dtype=np.float32, shape=(n, 4))
    imgs = np.lib.format.open_memmap(
        out_dir / f"{tag}.glyphimgs.npy", mode="w+", dtype=np.uint8, shape=(n, S, S)
    )

    i = 0
    for ci, unit in enumerate(tqdm(classes, desc="classes")):
        ch = glyph_char(unit)
        if not ch:
            continue
        made = 0
        tries = 0
        while made < args.per_class and tries < args.per_class * 8:
            tries += 1
            font = fonts[rng.randrange(len(fonts))]
            fill = rng.uniform(args.min_fill, args.max_fill)
            a = render_part(ch, font, S, fill, args.jitter, rng)
            if a is None:
                continue
            arr[i] = a
            imgs[i] = a  # for an isolated part the context view is the part itself
            lab[i] = ci
            gid[i] = i
            boxes[i] = (0.0, 0.0, 1.0, 1.0)
            i += 1
            made += 1

    for a in (arr, lab, gid, boxes, imgs):
        a.flush()
    meta = {"classes": classes, "size": S, "n": int(i), "glyphs": []}
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {i} font-rendered crops -> {out_dir}")


if __name__ == "__main__":
    main()
