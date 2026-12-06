"""Select multi-buhin roots (2-3 pure `99` blocks, no stretch) and extract
their recursively closed component set."""
from __future__ import annotations

import csv
import json
import random
import sys


def refs_of(data: str) -> set[str]:
    out = set()
    for seg in data.split("$"):
        c = seg.split(":")
        if c and c[0] == "99" and len(c) > 7:
            ref = c[7].strip()
            # `name@version` refers to a specific version; the newest-only dump
            # stores the base name.  Resolve to the base so the closure is
            # complete (the engine search also falls back to the base name).
            out.add(ref.split("@")[0])
    return out


def parse_blocks(data: str, max_blocks: int = 3):
    out = []
    for seg in data.split("$"):
        c = seg.split(":")
        if len(c) < 8 or c[0] != "99":
            return None
        try:
            sx, sy = int(c[1]), int(c[2])
            x1, y1, x2, y2 = (int(c[i]) for i in (3, 4, 5, 6))
            sx2 = int(c[9]) if len(c) > 9 and c[9] else 0
            sy2 = int(c[10]) if len(c) > 10 and c[10] else 0
        except ValueError:
            return None
        if (sx, sy, sx2, sy2) != (0, 0, 0, 0):
            return None
        if not (-60 <= x1 <= 260 and -60 <= y1 <= 260 and -60 <= x2 <= 260 and -60 <= y2 <= 260):
            return None
        out.append(c[7].strip())
    return out if 2 <= len(out) <= max_blocks else None


def main(dump: str, out_roots: str, out_sample: str, n_roots: int = 50, max_blocks: int = 3, min_blocks: int = 2) -> None:
    candidates = []
    data_by_name = {}
    with open(dump, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="|")
        next(reader)
        next(reader)
        for row in reader:
            if len(row) < 3:
                continue
            name = row[0].strip()
            data = row[2].strip()
            if not name.startswith("u"):
                continue
            blocks = parse_blocks(data, max_blocks)
            if blocks and len(blocks) >= min_blocks:
                candidates.append(name)
                data_by_name[name] = data

    random.seed(20261203)
    random.shuffle(candidates)
    roots = candidates[:n_roots]

    need = set(roots)
    found: dict[str, str] = {}
    for _ in range(8):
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
        new: set[str] = set()
        for name in need:
            if name in found:
                new |= refs_of(found[name])
        need = new - set(found)
    with open(out_roots, "w", encoding="utf-8") as f:
        f.write("\n".join(roots))
    with open(out_sample, "w", encoding="utf-8") as f:
        json.dump(found, f, ensure_ascii=False, indent=0)
    print(f"roots={len(roots)} closure={len(found)} missing={len(need)}", file=sys.stderr)


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "temp/dump/dump_newest_only.txt",
        sys.argv[2] if len(sys.argv) > 2 else "kageinv/multi_roots.txt",
        sys.argv[3] if len(sys.argv) > 3 else "kageinv/multi_sample.json",
        int(sys.argv[4]) if len(sys.argv) > 4 else 50,
        int(sys.argv[5]) if len(sys.argv) > 5 else 3,
        int(sys.argv[6]) if len(sys.argv) > 6 else 2,
    )
