"""
Analyze lv0 IDS file: per-line average stroke count → mean & variance.

Usage:
    python tools/analyze_strokes.py
"""

import math
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.normalize_lv1 import _STROKES
from idsparser.parser import _node_to_tree_str


def count_primitive_strokes(param: str) -> int:
    """Count strokes in primitive #(param)."""
    # ASCII-named primitives → 1 stroke each (H, T, S, P, D, N, Hg, ...)
    if all(ord(c) < 128 for c in param):
        return 1
    # CJK compound: split by '-', count chars in _STROKES
    total = 0
    for seg in param.split("-"):
        if seg == "":
            continue
        total += sum(1 for c in seg if c in _STROKES)
    return total


def count_ids_strokes(ids_str: str) -> int:
    """Count total strokes in a resolved IDS tree string."""
    total = 0
    i = 0
    while i < len(ids_str):
        if ids_str[i] == "#":
            j = ids_str.index(")", i) + 1
            param = ids_str[i + 2 : j - 1]
            total += count_primitive_strokes(param)
            i = j
        else:
            i += 1
    return total


def main():
    # Load the IDS database
    from idsparser import load_ids

    db = load_ids("ids/ids_lv0.txt")
    print(f"Loaded DB with {len(db)} entries")

    line_averages = []

    for key in tqdm(db._data, desc="Processing keys", mininterval=1.0):
        resolved = db.resolve(key)
        if not resolved:
            continue

        stroke_counts = []
        for node in resolved:
            tree_str = _node_to_tree_str(node)
            sc = count_ids_strokes(tree_str)
            stroke_counts.append(sc)

        avg = sum(stroke_counts) / len(stroke_counts)
        line_averages.append(avg)

    # Statistics
    n = len(line_averages)
    if n == 0:
        print("No data!")
        return

    mean = sum(line_averages) / n
    variance = sum((x - mean) ** 2 for x in line_averages) / n  # population
    std = math.sqrt(variance)

    print()
    print("=" * 50)
    print(f"Lines analyzed:       {n}")
    print(f"Mean (line avg):      {mean:.4f}")
    print(f"Variance:             {variance:.4f}")
    print(f"Std dev:              {std:.4f}")
    print(f"Min:                  {min(line_averages):.4f}")
    print(f"Max:                  {max(line_averages):.4f}")
    print("=" * 50)

    # Show distribution
    print()
    print("Distribution (5-stroke bins):")
    max_s = max(line_averages)
    bin_w = 5
    max_count = max(sum(1 for x in line_averages if lo <= x < lo + bin_w) for lo in range(0, int(max_s) + bin_w, bin_w))
    bar_width = 50
    for lo in range(0, int(max_s) + bin_w, bin_w):
        hi = lo + bin_w
        count = sum(1 for x in line_averages if lo <= x < hi)
        bar_len = max(1, int(count / max_count * bar_width)) if count and max_count else (1 if count else 0)
        bar = "█" * bar_len
        print(f"  [{lo:3d}, {hi:3d}): {count:5d}  {bar}")


if __name__ == "__main__":
    main()
