"""Recompose an IDS string from the real image gallery (no font rendering).

Rendering with a font introduces a style mismatch with the codecharts SVGs, so
the verification image is instead assembled from the dataset's own glyph images:
each component is drawn from its standalone image (same style variant when
available), pasted into the box that :func:`ids2img.layout.compute_frames`
assigns it.

That makes the composed image directly comparable to the input, which is what
the reranking stage needs — see arXiv 2211.13518 (tree-to-character matching)
and arXiv 2610.09449 (radical verification for candidates that global matching
ranks incorrectly).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids2img.layout import compute_frames
from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, parse_node

GRID = 200.0


class Gallery:
    """Component unit -> list of standalone glyph images (lazily loaded)."""

    def __init__(self, img_dir: str | Path, size: int = 72, cache_size: int = 4000):
        self.img_dir = Path(img_dir)
        self.size = size
        self._cache: dict[str, np.ndarray | None] = {}
        self._per_unit = cache_size

    def _load(self, path: Path) -> np.ndarray | None:
        try:
            img = Image.open(path).convert("L").resize((self.size, self.size), Image.BILINEAR)
        except Exception:  # noqa: BLE001
            return None
        return np.asarray(img, dtype=np.uint8)

    def images_for(self, unit: str, variant: str = "") -> list[np.ndarray]:
        key = f"{unit}|{variant}"
        if key in self._cache:
            v = self._cache[key]
            return [] if v is None else [v]
        candidates: list[Path] = []
        if unit.startswith("#("):
            from tools.decompose_strokes import _CODE_TO_STROKE

            code = ""
            for tok in unit[2:-1].replace("-", " ").split():
                if tok in _CODE_TO_STROKE:
                    code = tok
                    break
            ch = _CODE_TO_STROKE.get(code, "")
            if ch:
                candidates = [self.img_dir / f"{ch}_{variant}.png"] if variant else []
                candidates += [self.img_dir / f"{ch}_G.png", self.img_dir / f"{ch}_T.png"]
        else:
            candidates = [self.img_dir / f"{unit}_{variant}.png"] if variant else []
            candidates += [self.img_dir / f"{unit}_G.png", self.img_dir / f"{unit}_T.png"]
        out: list[np.ndarray] = []
        for p in candidates:
            if p.exists():
                a = self._load(p)
                if a is not None:
                    out.append(a)
                    break
        self._cache[key] = out[0] if out else None
        if len(self._cache) > self._per_unit:
            self._cache.clear()
        return out


def _units(ids: str) -> list[str]:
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


def compose(ids: str, gallery: Gallery, size: int = 72, variant: str = "") -> np.ndarray | None:
    """Assemble *ids* from gallery images.  Returns a (size, size) uint8 image."""
    try:
        frames = compute_frames(ids)
        units = _units(ids)
    except Exception:  # noqa: BLE001 - malformed candidate
        return None
    if len(units) != len(frames) or not frames:
        return None

    canvas = np.full((size, size), 255, dtype=np.uint8)
    scale = size / GRID
    for unit, fr in zip(units, frames):
        imgs = gallery.images_for(unit, variant)
        if not imgs:
            return None
        x0 = int(round(fr["x"] * scale))
        y0 = int(round(fr["y"] * scale))
        w = max(1, int(round(fr["w"] * scale)))
        h = max(1, int(round(fr["h"] * scale)))
        patch = np.asarray(Image.fromarray(imgs[0]).resize((w, h), Image.BILINEAR), dtype=np.uint8)
        x1, y1 = min(size, x0 + w), min(size, y0 + h)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = patch[: y1 - y0, : x1 - x0]
        # paint only the ink, so overlapping boxes do not erase neighbours
        region = canvas[y0:y1, x0:x1]
        np.minimum(region, patch, out=region)
    return canvas


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Soft IoU on inverted intensities (1 = identical ink)."""
    x = (255.0 - a.astype(np.float32)) / 255.0
    y = (255.0 - b.astype(np.float32)) / 255.0
    inter = np.minimum(x, y).sum()
    union = np.maximum(x, y).sum()
    return float(inter / union) if union > 1e-6 else 0.0


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_extj.jsonl")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="temp/compose_check.png")
    args = ap.parse_args()

    root = Path(args.data_root)
    gal = Gallery(root / "images")
    rows = [json.loads(l) for l in (root / args.labels).read_text(encoding="utf-8").splitlines() if l][: args.n]

    tiles = []
    for e in rows:
        variant = e["file"][:-4].rsplit("_", 1)[-1]
        target = Image.open(root / "images" / e["file"]).convert("L").resize((72, 72), Image.BILINEAR)
        comp = compose(e["ids"], gal, 72, variant)
        tiles.append((np.asarray(target), comp, similarity(np.asarray(target), comp) if comp is not None else -1))

    sheet = Image.new("L", (72 * len(tiles) + 4 * (len(tiles) + 1), 150), 255)
    for i, (tgt, comp, s) in enumerate(tiles):
        x = 4 + i * 76
        sheet.paste(Image.fromarray(tgt), (x, 4))
        if comp is not None:
            sheet.paste(Image.fromarray(comp), (x, 78))
    sheet.save(args.out)
    sims = [s for _, _, s in tiles]
    print("compose self-similarity:", [round(s, 3) for s in sims])
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
