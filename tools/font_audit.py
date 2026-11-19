"""Per-font audit of the style-diversity corpus: is a font a new *shape* or a new *weight*?

The mix exists to teach component shapes, so a font is useful in proportion to how
much it varies shape at comparable weight.  A bold sans face at the same frame
coverage is mostly a *weight* shift, and weight is already covered by
`--stroke-jitter` and by the corpus's own G/V split.  This tool measures the one
number that separates the two cases: the mean ink fraction of a font's renders
against the codechart render of the same character.

    ratio ≈ 1.0   weight matches the chart corpus; only the shapes differ
    ratio > 1.6   a bold face: the model would see a darker prior, not a new shape
    ratio < 0.7   a hairline face: same problem in the other direction

Coverage is matched to 0.708 by `tools/gen_font_glyphs.py` (measured, see
HISTORY 5.21.3), so this ratio is not contaminated by glyph size.

Usage
-----
    python -m tools.font_audit --font-labels data_fonts384/labels.jsonl --per-font 120
    python -m tools.font_audit --out temp/gen/font_audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def ink(path: Path) -> float:
    a = np.asarray(Image.open(path).convert("L"))
    return float((a < 128).mean())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-labels", default="data_fonts384/labels.jsonl")
    ap.add_argument("--chart-labels", default="data_hi/labels_c150.jsonl")
    ap.add_argument("--per-font", type=int, default=120)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    chart = {}
    for line in Path(args.chart_labels).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        chart.setdefault(r["composed"], r["file"])

    by_font: dict[str, list[dict]] = defaultdict(list)
    for line in Path(args.font_labels).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        if r["composed"] in chart:
            by_font[r["font"]].append(r)

    rows = []
    for font in sorted(by_font):
        sample = by_font[font][: args.per_font]
        # Per-character ratio, then the median over characters.  A font that
        # happens to cover thin-stroke characters would otherwise inherit a lower
        # chart mean than a font covering dense ones, and the comparison would
        # measure the character sample instead of the typeface.
        per_char = []
        ink_f, ink_c = [], []
        for r in sample:
            f = ink(Path(args.font_labels).parent / r["file"])
            c = ink(Path("data_hi/images") / chart[r["composed"]])
            ink_f.append(f)
            ink_c.append(c)
            if c > 1e-4:
                per_char.append(f / c)
        rows.append({
            "font": font,
            "n": len(sample),
            "ink_font": round(float(np.mean(ink_f)), 4),
            "ink_chart": round(float(np.mean(ink_c)), 4),
            "ratio": round(float(np.median(per_char)), 3),
        })
    rows.sort(key=lambda r: r["ratio"])
    print(f"{'font':34s}{'n':>5s}{'ink_font':>10s}{'ink_chart':>11s}{'ratio':>8s}")
    for r in rows:
        print(f"{r['font']:34s}{r['n']:5d}{r['ink_font']:10.4f}{r['ink_chart']:11.4f}{r['ratio']:8.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
