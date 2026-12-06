"""Statistics of `99` (buhin / component) usage in a GlyphWiki dump.

KAGE component line layout:
    99:sx:sy:x1:y1:x2:y2:name:sx2:sy2
The component's own 200x200 space is mapped into the box (x1,y1)-(x2,y2),
then `stretch` is applied along each axis using (sx,sx2) / (sy,sy2).
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict


def parse_buhin(seg: str):
    c = seg.split(":")
    if len(c) < 8 or c[0] != "99":
        return None
    try:
        sx, sy = int(float(c[1])), int(float(c[2]))
        x1, y1, x2, y2 = (int(float(c[i])) for i in (3, 4, 5, 6))
    except ValueError:
        return None
    name = c[7].strip()
    try:
        sx2 = int(float(c[9])) if len(c) > 9 and c[9] else 0
        sy2 = int(float(c[10])) if len(c) > 10 and c[10] else 0
    except ValueError:
        sx2 = sy2 = 0
    return sx, sy, x1, y1, x2, y2, name, sx2, sy2


def main(dump: str) -> None:
    rows = 0
    with_buhin = 0
    pure_buhin = 0
    total_buhin = 0
    names = Counter()
    top_counts = Counter()
    placements = Counter()
    stretch = Counter()
    identity = 0
    single_identity = 0
    char_j = 0
    graph: dict[str, set[str]] = defaultdict(set)
    data_by_name: dict[str, str] = {}

    with open(dump, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="|")
        next(reader)
        next(reader)
        for row in reader:
            if len(row) < 3:
                continue
            rows += 1
            name = row[0].strip()
            data = row[2].strip()
            data_by_name[name] = data
            segs = [s.strip() for s in data.split("$") if s.strip()]
            bs = [parse_buhin(s) for s in segs]
            bs = [b for b in bs if b]
            if not bs:
                continue
            with_buhin += 1
            total_buhin += len(bs)
            top_counts[len(bs)] += 1
            if len(bs) == len(segs):
                pure_buhin += 1
            if len(bs) == 1 and bs[0][2:6] == (0, 0, 200, 200) and bs[0][0] == 0 and bs[0][1] == 0:
                single_identity += 1
            for sx, sy, x1, y1, x2, y2, ref, sx2, sy2 in bs:
                names[ref] += 1
                placements[(x1, y1, x2, y2)] += 1
                stretch[(sx, sy, sx2, sy2)] += 1
                if (sx, sy, x1, y1, x2, y2, sx2, sy2) == (0, 0, 0, 0, 200, 200, 0, 0):
                    identity += 1
                if ref.endswith("-j"):
                    char_j += 1
                graph[name].add(ref)

    # Depth / cycles on the component graph (limit to names that occur as refs).
    refs = set(names)
    depth_cache: dict[str, int] = {}
    cycle_nodes: set[str] = set()

    def depth(n: str, stack: frozenset[str]) -> int:
        if n in depth_cache:
            return depth_cache[n]
        if n in stack:
            cycle_nodes.add(n)
            return 0
        d = 1
        for m in graph.get(n, ()):
            if m in refs:
                d = max(d, 1 + depth(m, stack | {n}))
        depth_cache[n] = d
        return d

    for n in list(refs)[:20000]:
        depth(n, frozenset())

    print(f"rows={rows}")
    print(f"glyphs_with_top_level_buhin={with_buhin} ({with_buhin / rows:.1%})")
    print(f"pure_buhin_glyphs={pure_buhin} ({pure_buhin / rows:.1%})")
    print(f"total_top_level_buhin_lines={total_buhin}")
    print(f"distinct_referenced_names={len(names)}")
    print(f"identity_component_lines={identity}")
    print(f"single_identity_component_glyphs={single_identity}")
    print(f"top_level_counts={dict(sorted(top_counts.items())[:12])}")
    print("top_components:")
    for n, c in names.most_common(25):
        print(f"  {n}\t{c}")
    print(f"names_ending_-j={char_j} ({char_j / total_buhin:.1%} of lines)")
    print(f"sample_placement={placements.most_common(8)}")
    print(f"sample_stretch={stretch.most_common(8)}")
    print(f"cycle_nodes_in_first_20k={len(cycle_nodes)}")
    if cycle_nodes:
        print("  examples:", list(cycle_nodes)[:10])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "temp/dump/dump_newest_only.txt")
