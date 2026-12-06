"""Select glyphs made of exactly one buhin + one `0` transform line, and
extract the recursively closed component set."""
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
            out.add(c[7].strip().split("@")[0])
    return out


def main(dump: str, out_roots: str, out_sample: str, n: int = 20) -> None:
    candidates = []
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
            segs = [s for s in data.split("$") if s]
            if len(segs) != 2:
                continue
            n99 = sum(1 for s in segs if s.startswith("99:"))
            n0 = sum(1 for s in segs if s.startswith("0:"))
            if n99 != 1 or n0 != 1:
                continue
            z = [s for s in segs if s.startswith("0:")][0].split(":")
            if len(z) < 7:
                continue
            if z[1] not in ("97", "98", "99"):
                continue
            candidates.append(name)
    random.seed(20261203)
    random.shuffle(candidates)
    roots = candidates[:n]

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
        sys.argv[2] if len(sys.argv) > 2 else "kageinv/transform_roots.txt",
        sys.argv[3] if len(sys.argv) > 3 else "kageinv/transform_sample.json",
        int(sys.argv[4]) if len(sys.argv) > 4 else 20,
    )
