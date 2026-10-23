"""Real-image gallery for component matching.

Instead of rendering an IDS with a font (which introduces a style mismatch with
the codecharts SVGs), match against the *actual images in the dataset*: every
component unit is itself a character, so the dataset already contains clean
standalone glyph images for it.

Gallery entry for unit ``口.``  =  the standalone images of ``口`` (all variants).
Query   = the crop of that component inside a larger glyph.

Similarity is a soft IoU after scale/position normalisation, maximised over a
small translation search so that an off-centre crop still matches.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def unit_char(unit: str) -> str:
    """``口.`` -> ``口``; ``#(H)`` is not a character."""
    if unit.startswith("#(") or not unit:
        return ""
    ch = unit[0]
    return ch if not ch.isascii() else ""


def _load_norm(path: Path, size: int) -> np.ndarray | None:
    """Load a glyph image as a size×size float array, ink-normalised to [0,1]."""
    try:
        img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    except Exception:  # noqa: BLE001
        return None
    a = 255.0 - np.asarray(img, dtype=np.float32)
    m = a.max()
    return a / m if m > 1 else None


class Gallery:
    """Nearest-image matching against the real glyph images of the dataset."""

    def __init__(self, size: int = 32, max_per_unit: int = 6):
        self.size = size
        self.max_per_unit = max_per_unit
        # unit -> (N, size, size) float32
        self.templates: dict[str, np.ndarray] = {}
        self.n_images: dict[str, int] = {}

    @classmethod
    def build(
        cls,
        data_root: str | Path,
        labels_file: str = "labels_c150.jsonl",
        units: set[str] | None = None,
        size: int = 32,
        max_per_unit: int = 6,
    ) -> "Gallery":
        root = Path(data_root)
        img_dir = root / "images"
        g = cls(size=size, max_per_unit=max_per_unit)

        # char -> list of image paths (all variants)
        by_char: dict[str, list[Path]] = {}
        for line in (root / labels_file).read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            e = json.loads(line)
            ch = e.get("composed")
            if not ch:
                continue
            by_char.setdefault(ch, []).append(img_dir / e["file"])

        if units is None:
            units = set()
        for unit in sorted(units):
            ch = unit_char(unit)
            paths = by_char.get(ch, [])
            if not paths:
                continue
            # Prefer variant images that differ, so the gallery sees style variety.
            arrs = []
            for p in paths[: max_per_unit * 3]:
                a = _load_norm(p, size)
                if a is not None:
                    arrs.append(a)
                if len(arrs) >= max_per_unit:
                    break
            if arrs:
                g.templates[unit] = np.stack(arrs)
                g.n_images[unit] = len(arrs)
        return g

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            size=self.size,
            units=np.array(sorted(self.templates), dtype=object),
            **{f"t_{i}": self.templates[u] for i, u in enumerate(sorted(self.templates))},
        )

    # ── querying ─────────────────────────────────────────────────────
    def crop_tensor(self, crop: Image.Image) -> np.ndarray:
        a = 255.0 - np.asarray(crop.convert("L").resize((self.size, self.size), Image.BILINEAR), dtype=np.float32)
        m = a.max()
        return a / m if m > 1 else a

    def score(self, crop: np.ndarray, unit: str, shifts: int = 2) -> float:
        """Best soft-IoU between *crop* and any gallery image of *unit*."""
        tpl = self.templates.get(unit)
        if tpl is None:
            return 0.0
        best = 0.0
        for k in range(tpl.shape[0]):
            t = tpl[k]
            for dy in range(-shifts, shifts + 1):
                for dx in range(-shifts, shifts + 1):
                    tt = np.roll(np.roll(t, dy, axis=0), dx, axis=1)
                    inter = np.minimum(crop, tt).sum()
                    union = np.maximum(crop, tt).sum()
                    s = inter / union if union > 1e-6 else 0.0
                    if s > best:
                        best = s
        return best

    def rank(self, crop: Image.Image, candidates: list[str]) -> list[tuple[str, float]]:
        c = self.crop_tensor(crop)
        scored = [(u, self.score(c, u)) for u in candidates if u in self.templates]
        return sorted(scored, key=lambda kv: -kv[1])


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--units-from", default="data_codecharts/vocab_c150_sub.txt")
    args = ap.parse_args()

    units = set()
    from model.tokenizer import IDSTokenizer, is_component_unit

    tok = IDSTokenizer.load_vocab(args.units_from)
    units = set(tok._components)
    g = Gallery.build(args.data_root, args.labels, units)
    print(f"gallery units {len(g.templates)} / {len(units)} requested")
    missing = sorted(u for u in units if u not in g.templates)
    print(f"missing {len(missing)}: {missing[:12]}")


if __name__ == "__main__":
    main()
