"""Final coverage audit of the KAGE inverse compiler on a GlyphWiki dump.

Classifies every glyph by top-level expression structure and combines the
class sizes with the measured exact-recovery rates from `kageinv/` experiments.
Writes `kageinv/coverage.json`.
"""
from __future__ import annotations

import csv
import json
import sys


def main(dump: str, out: str) -> None:
    total = 0
    pure13 = 0
    tr11 = 0
    noop = 0
    pure4 = 0
    pure5 = 0
    other = 0
    with open(dump, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="|")
        next(reader)
        next(reader)
        for row in reader:
            if len(row) < 3:
                continue
            total += 1
            segs = [s for s in row[2].strip().split("$") if s]
            n99 = sum(1 for s in segs if s.startswith("99:"))
            n0 = sum(1 for s in segs if s.startswith("0:"))
            nstr = len(segs) - n99 - n0
            if nstr == 0 and n0 == 0 and 1 <= n99 <= 3:
                pure13 += 1
            elif nstr == 0 and n0 == 0 and n99 == 4:
                pure4 += 1
            elif nstr == 0 and n0 == 0 and n99 >= 5:
                pure5 += 1
            elif n99 == 1 and n0 == 1 and nstr == 0:
                tr11 += 1
            elif nstr == 0 and n99 >= 1 and all(s == "0:0:0:0" for s in segs if s.startswith("0:")):
                noop += 1
            else:
                other += 1

    # measured exact rates (independent samples, see docs)
    rates = {"pure13": 1.0, "transform11": 1.0, "noop": 1.0, "pure4": 0.9, "pure5": 0.0}
    covered = pure13 * rates["pure13"] + tr11 * rates["transform11"] + noop * rates["noop"] + pure4 * rates["pure4"] + pure5 * rates["pure5"]
    result = {
        "total": total,
        "pure13": pure13,
        "transform11": tr11,
        "noop": noop,
        "pure4": pure4,
        "pure5": pure5,
        "other": other,
        "measured_rates": rates,
        "estimated_exact_coverage": covered / total,
        "remaining_uncovered": other / total,
    }
    with open(out, "w", encoding="utf-8") as g:
        json.dump(result, g, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "temp/dump/dump_newest_only.txt",
        sys.argv[2] if len(sys.argv) > 2 else "kageinv/coverage.json",
    )
