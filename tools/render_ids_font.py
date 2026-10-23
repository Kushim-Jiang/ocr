"""Render an arbitrary IDS string with a real font, for render-and-compare.

The repo's ``ids2img`` renderer needs a GlyphWiki dump; this one composes the
component glyphs straight out of a TTF, which is enough to *rank candidates*:
every candidate is rendered the same way, so a systematic style difference with
the input cancels out.

Usage::

    python -m tools.render_ids_font "⿰日月" --font temp/fonts/BabelStoneHan.ttf --out temp/x.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids2img.layout import compute_frames
from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, IDSRef, parse_node
from tools.decompose_strokes import _CODE_TO_STROKE

GRID = 200.0

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font(path: str, size: int):
    key = (path, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]


def _draw_centered(draw: ImageDraw.ImageDraw, ch: str, box: tuple[float, float, float, float],
                   img_size: int, font_path: str) -> None:
    """Draw *ch* fitted and centred inside *box* (GRID coordinates)."""
    x, y, w, h = box
    scale = img_size / GRID
    bw, bh = max(1, int(w * scale)), max(1, int(h * scale))
    cx, cy = x * scale + bw / 2, y * scale + bh / 2

    # Binary-search the largest font size that fits the box.
    lo, hi = 4, max(8, int(min(bw, bh) * 1.15))
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        f = _font(font_path, mid)
        l, t, r, b = draw.textbbox((0, 0), ch, font=f)
        if (r - l) <= bw and (b - t) <= bh:
            best = (f, l, t, r, b)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        best = (*_textbbox(draw, ch, font_path, max(4, int(min(bw, bh) * 0.6))),)
        f = _font(font_path, max(4, int(min(bw, bh) * 0.6)))
        l, t, r, b = best
    else:
        f, l, t, r, b = best
    draw.text((cx - (l + r) / 2, cy - (t + b) / 2), ch, font=f, fill=0)


def _textbbox(draw, ch, font_path, size):
    f = _font(font_path, size)
    l, t, r, b = draw.textbbox((0, 0), ch, font=f)
    return l, t, r, b


def _leaf_glyph(node: IDSLeaf) -> str:
    return node.char


def _primitive_glyph(node: IDSPrimitive) -> str | None:
    content = node.params
    out = []
    for tok in content.split():
        if tok in _CODE_TO_STROKE:
            out.append(_CODE_TO_STROKE[tok])
        elif tok in ("-", "z", "b", "w", "d"):
            continue
        else:
            return None
    return out[0] if out else None


def render_ids_font(
    ids_str: str,
    font_path: str,
    size: int = 128,
    bg: int = 255,
    fg: int = 0,
) -> Image.Image | None:
    """Render *ids_str* with *font_path*.  Returns None if a part cannot be drawn."""
    try:
        node = parse_node(ids_str)
        frames = compute_frames(ids_str)
    except Exception:  # noqa: BLE001 - malformed candidate
        return None
    if not frames:
        return None

    img = Image.new("L", (size, size), bg)
    draw = ImageDraw.Draw(img)
    for fr in frames:
        part = fr["part"]
        box = (fr["x"], fr["y"], fr["w"], fr["h"])
        if part.startswith("#("):
            glyph = _primitive_glyph(IDSPrimitive(part[2:-1]))
        else:
            glyph = part
        if not glyph:
            return None
        try:
            _draw_centered(draw, glyph, box, size, font_path)
        except Exception:  # noqa: BLE001 - font lacks the glyph
            return None
    return img


def ink_ratio(img: Image.Image, thresh: int = 128) -> float:
    a = np.asarray(img.convert("L"), dtype=np.uint8)
    return float((a < thresh).mean())


def similarity(a: Image.Image, b: Image.Image, blur: int = 1) -> float:
    """Soft IoU between two glyph images (tolerant to small offsets)."""
    from PIL import ImageFilter

    x = 255 - np.asarray(a.convert("L").filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)
    y = 255 - np.asarray(b.convert("L").filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)
    x /= max(1e-6, x.max())
    y /= max(1e-6, y.max())
    inter = np.minimum(x, y).sum()
    union = np.maximum(x, y).sum()
    return float(inter / max(1e-6, union))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids")
    ap.add_argument("--font", default="temp/fonts/BabelStoneHan.ttf")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out", default="temp/render_ids.png")
    args = ap.parse_args()
    img = render_ids_font(args.ids, args.font, args.size)
    if img is None:
        raise SystemExit("could not render")
    img.save(args.out)
    print(f"{args.out}  ink={ink_ratio(img):.3f}")


if __name__ == "__main__":
    main()
