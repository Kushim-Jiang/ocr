"""Extract component-free, axis-aligned, all-type-1 glyphs from the dump.

These are the easiest exact-inversion class: every stroke is a straight line
whose spine is horizontal or vertical.  They are used as the first benchmark
for `invert_batch.cjs`.
"""
from __future__ import annotations

import csv
import json
import sys


def main(dump: str, out: str, limit: int = 0) -> None:
    kept = 0
    with open(dump, encoding="utf-8", newline="") as f, open(out, "w", encoding="utf-8") as g:
        reader = csv.reader(f, delimiter="|")
        next(reader)
        next(reader)
        for row in reader:
            if len(row) < 3:
                continue
            name = row[0].strip()
            data = row[2].strip()
            segs = [s.strip() for s in data.split("$") if s.strip()]
            if not segs:
                continue
            if any(s.startswith("99") or s.startswith("0") for s in segs):
                continue
            ok = True
            for s in segs:
                c = s.split(":")
                try:
                    t = int(float(c[0]))
                    x1, y1, x2, y2 = (float(c[i]) for i in (3, 4, 5, 6))
                except (ValueError, IndexError):
                    ok = False
                    break
                if t != 1 or not (x1 == x2 or y1 == y2):
                    ok = False
                    break
            if not ok:
                continue
            g.write(json.dumps({"name": name, "data": data}, ensure_ascii=False) + "\n")
            kept += 1
            if limit and kept >= limit:
                break
    print(f"{kept} glyphs -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "temp/dump/dump_newest_only.txt",
        sys.argv[2] if len(sys.argv) > 2 else "kageinv/axis1.jsonl",
        int(sys.argv[3]) if len(sys.argv) > 3 else 0,
    )
