"""Synthesise unlimited glyph training data from the GlyphWiki dump.

Why: the crops used for training came from heuristic IDS layout boxes matched
against the codechart renders.  Those boxes do not agree with the real glyph
(measured self-similarity of a correct IDS was 0.03-0.13), so the supervision
carried label noise, and an overfit test plateaued at 87%.

When *we* compose the glyph we know the box of every part exactly.  The same
GlyphWiki dump that renders any character also renders any *combination* of
parts, so:

  * supervision is noise-free (exact boxes),
  * the number of distinct compositions is unlimited,
  * the layout parameters (size split, gaps, jitter) are ours to choose, so the
    generator can be aimed at the distribution the model gets tested on.

Composition is done by rendering each part with the kage engine and pasting it
into its box, which keeps the box exact by construction.
"""

from __future__ import annotations

import io
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

GRID_UNITS = 200.0


@dataclass
class Frame:
    x: float
    y: float
    w: float
    h: float


class SvgPartSource:
    """Part images rendered from the codechart SVG paths.

    The kage/GlyphWiki renderer draws uniform thin lines, which is a different
    style from the codechart SVGs the model is tested on: a model trained on
    kage compositions scored 0.11 leaf accuracy on real Ext J.  Rendering the
    parts from the *same* SVG paths as the test images keeps the style
    identical while still letting us choose the layout (and therefore know the
    boxes exactly).
    """

    def __init__(self, data_file: str | Path = "temp/17.0.0.txt", cache_size: int = 40000):
        self.paths: dict[str, str] = {}
        self.variants: dict[str, list[str]] = {}
        for line in Path(data_file).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            src, d = parts[0].strip(), parts[1].strip()
            stem = src[:-4] if src.endswith(".png") else src
            if "_" in stem:
                ch, var = stem.rsplit("_", 1)
            else:
                ch, var = stem, ""
            self.paths.setdefault(f"{ch}|{var}", d)
            self.variants.setdefault(ch, []).append(var)
        self._cache: dict[str, np.ndarray | None] = {}
        self._cache_size = cache_size
        self.misses = 0

    def _path_for(self, ch: str, variant: str) -> str | None:
        d = self.paths.get(f"{ch}|{variant}")
        if d:
            return d
        for v in ("", "G", "T", "H", "J", "K", "P"):
            d = self.paths.get(f"{ch}|{v}")
            if d:
                return d
        vs = self.variants.get(ch)
        if vs:
            return self.paths.get(f"{ch}|{vs[0]}")
        return None

    def image(self, unit: str, size: int, variant: str = "") -> np.ndarray | None:
        key = f"{unit}|{variant}@{size}"
        if key in self._cache:
            return self._cache[key]
        from tools.decompose_strokes import _CODE_TO_STROKE
        from tools.render_hires import _render_one

        if unit.startswith("#("):
            ch = ""
            for tok in unit[2:-1].replace("-", " ").split():
                if tok in _CODE_TO_STROKE:
                    ch = _CODE_TO_STROKE[tok]
                    break
        else:
            ch = unit[0]
        a = None
        d = self._path_for(ch, variant) if ch else None
        if d:
            import tempfile

            with tempfile.TemporaryDirectory() as td:
                name = "p.png"
                ok = _render_one((name, d, size, td))[1]
                if ok:
                    a = np.asarray(Image.open(Path(td) / name).convert("L"), dtype=np.uint8)
        if a is not None:
            ink = a < 200
            if not ink.any():
                a = None
            else:
                ys, xs = np.where(ink)
                a = a[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
                h, w = a.shape
                side = max(h, w)
                sq = np.full((side, side), 255, dtype=np.uint8)
                sq[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = a
                a = sq
        if len(self._cache) > self._cache_size:
            self._cache.clear()
        self._cache[key] = a
        if a is None:
            self.misses += 1
        return a


class Synthesizer:
    """Render IDS trees composed from GlyphWiki parts, with exact boxes."""

    def __init__(
        self,
        dump: str | Path = "temp/dump/dump_newest_only.txt",
        cache_size: int = 30000,
        source: str = "kage",
        variant: str = "",
    ):
        self.source = source
        self.variant = variant
        self._svg: SvgPartSource | None = None
        self.renderer = None
        if source == "svg":
            self._svg = SvgPartSource()
        else:
            from ids2img import IDSRenderer

            self.renderer = IDSRenderer(glyphwiki_dump=dump)
        self._cache: dict[str, np.ndarray | None] = {}
        self._cache_size = cache_size
        self.misses = 0

    def _glyph_for(self, part: str) -> str:
        """Map a unit to a drawable glyph: ``#(H)`` -> ``一``, ``口.`` -> ``口``."""
        if part.startswith("#("):
            from tools.decompose_strokes import _CODE_TO_STROKE

            for tok in part[2:-1].replace("-", " ").split():
                if tok in _CODE_TO_STROKE:
                    return _CODE_TO_STROKE[tok]
            return ""
        return part[0] if part and not part[0].isascii() else ""

    # ── part rendering ──────────────────────────────────────────────
    def part_image(self, part: str, size: int) -> np.ndarray | None:
        """Grayscale image of one part, ink-tight and centred."""
        key = f"{part}@{size}"
        if key in self._cache:
            return self._cache[key]
        if self._svg is not None:
            a = self._svg.image(part, size, self.variant)
            if len(self._cache) > self._cache_size:
                self._cache.clear()
            self._cache[key] = a
            if a is None:
                self.misses += 1
            return a
        glyph = self._glyph_for(part)
        a = None
        if glyph:
            try:
                img = self.renderer.render_ids(glyph, size)
                a = np.asarray(img.convert("L"), dtype=np.uint8)
            except Exception:  # noqa: BLE001 - part not in the dump
                a = None
        if a is not None:
            ink = a < 200
            if not ink.any():
                a = None
            else:
                ys, xs = np.where(ink)
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                a = a[y0:y1, x0:x1]
                # square it so the aspect ratio is not distorted on paste
                h, w = a.shape
                side = max(h, w)
                sq = np.full((side, side), 255, dtype=np.uint8)
                sq[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = a
                a = sq
        if len(self._cache) > self._cache_size:
            self._cache.clear()
        self._cache[key] = a
        if a is None:
            self.misses += 1
        return a

    # ── composition ─────────────────────────────────────────────────
    def compose(
        self,
        parts: list[str],
        frames: list[Frame],
        out_size: int = 72,
        jitter: float = 0.0,
        rng: random.Random | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float, float, float]]] | None:
        """Render parts at the given frames; returns (image, boxes in [0,1])."""
        scale = out_size / GRID_UNITS
        canvas = np.full((out_size, out_size), 255, dtype=np.uint8)
        boxes: list[tuple[float, float, float, float]] = []
        rng = rng or random.Random()

        for part, fr in zip(parts, frames):
            x, y, w, h = fr.x, fr.y, fr.w, fr.h
            if jitter:
                dx = rng.uniform(-jitter, jitter) * w
                dy = rng.uniform(-jitter, jitter) * h
                sw = 1.0 + rng.uniform(-jitter, jitter)
                sh = 1.0 + rng.uniform(-jitter, jitter)
                cx, cy = x + w / 2 + dx, y + h / 2 + dy
                w, h = w * sw, h * sh
                x, y = cx - w / 2, cy - h / 2

            pw = max(2, int(round(w * scale)))
            ph = max(2, int(round(h * scale)))
            # render generously then downsample, so small boxes stay legible
            src = self.part_image(part, max(pw, ph, 40))
            if src is None:
                return None
            piece = np.asarray(Image.fromarray(src).resize((pw, ph), Image.BILINEAR), dtype=np.uint8)

            x0 = int(round(x * scale))
            y0 = int(round(y * scale))
            x1, y1 = x0 + pw, y0 + ph
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(out_size, x1), min(out_size, y1)
            if cx1 <= cx0 or cy1 <= cy0:
                boxes.append((0.0, 0.0, 0.0, 0.0))
                continue
            region = canvas[cy0:cy1, cx0:cx1]
            patch = piece[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
            np.minimum(region, patch, out=region)

            boxes.append((x0 / out_size, y0 / out_size, pw / out_size, ph / out_size))

        return canvas, boxes

    # ── IDS rendering (for verification / whole-glyph images) ───────
    def render_ids(self, ids: str, size: int = 96) -> np.ndarray | None:
        try:
            img = self.renderer.render_ids(ids, size)
        except Exception:  # noqa: BLE001
            return None
        a = np.asarray(img.convert("L"), dtype=np.uint8)
        return a if (a < 200).any() else None


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="⿰日月")
    ap.add_argument("--out", default="temp/synth_demo.png")
    args = ap.parse_args()
    import time

    t = time.time()
    syn = Synthesizer()
    print(f"synthesizer ready in {time.time()-t:.1f}s")

    ids = args.ids
    whole = syn.render_ids(ids, 192)
    print("render_ids ok" if whole is not None else "render_ids FAILED")
    if whole is not None:
        Image.fromarray(whole).save(args.out)


if __name__ == "__main__":
    main()
