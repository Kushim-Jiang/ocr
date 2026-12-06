"""Extract a small, recursively closed set of GlyphWiki glyphs.

Used by the buhin probe: a root glyph's `99` references must be resolved down to
stroke data before the engine can render it.
"""
from __future__ import annotations

import csv
import json
import sys


def refs_of(data: str) -> set[str]:
    out = set()
    for seg in data.split("$"):
        c = seg.split(":")
        if c and c[0] == "99" and len(c) > 7:
            out.add(c[7].strip())
    return out


def main(dump: str, roots: list[str], out: str) -> None:
    need = set(roots)
    found: dict[str, str] = {}
    for _ in range(6):
        if not need:
            break
        with open(dump, encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter="|")
            next(reader)
            next(reader)
            for row in reader:
                if len(row) < 3:
                    continue
                name = row[0].strip()
                if name in need:
                    found[name] = row[2].strip()
        new = set()
        for name in need:
            if name in found:
                new |= refs_of(found[name])
        need = new - set(found)
        print(f"pass: found={len(found)} still_need={len(need)}", file=sys.stderr)
    missing = sorted(set(roots) - set(found))
    with open(out, "w", encoding="utf-8") as g:
        json.dump(found, g, ensure_ascii=False, indent=0)
    print(f"wrote {len(found)} glyphs to {out}; missing roots={missing}", file=sys.stderr)


if __name__ == "__main__":
    roots = sys.argv[1].split(",") if len(sys.argv) > 1 else [
        "u6f22", "u660e", "u8a9e", "u8ab2", "u6c34", "u5b57", "u5b66", "u6821",
        "u65e5", "u6708", "u6728", "u6797", "u68ee", "u53e3", "u7530", "u7537",
        "u5973", "u5b50", "u5b89", "u5bb6",
    ]
    main(
        sys.argv[2] if len(sys.argv) > 2 else "temp/dump/dump_newest_only.txt",
        roots,
        sys.argv[3] if len(sys.argv) > 3 else "kageinv/buhin_sample.json",
    )
