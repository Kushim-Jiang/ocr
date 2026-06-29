"""Compute stroke counts for all characters in ids_lv0.txt.

Each IDSPrimitive (#(...)) in the resolved tree = 1 stroke.
Reports count per character, plus mean and standard deviation.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids
from idsparser.parser import (
    IDSComposite,
    IDSLeaf,
    IDSPrimitive,
    IDSRef,
    IDSBracket,
    IDSNode,
)


def count_strokes(node: IDSNode, db: IDSDB | None = None) -> int:
    """Count IDSPrimitive leaf nodes in a resolved tree (each = 1 stroke).

    If an IDSLeaf remains unresolved (CJK char not found in DB with its
    suffix key), fall back to looking up its base form (*) or the char itself.
    """
    if isinstance(node, IDSPrimitive):
        return 1
    if isinstance(node, IDSComposite):
        return sum(count_strokes(c, db) for c in node.children)
    if isinstance(node, IDSLeaf) and db is not None:
        # Try the exact suffix key first, then fall back
        for suffix in [node.suffix, "*", ""]:
            if not suffix:
                key = node.char + "*"
            else:
                key = node.char + suffix
            resolved = db.resolve(key)
            if resolved:
                return count_strokes(resolved[0], db)
        # Last resort: treat the character itself as 1 "unit" (shouldn't happen)
        return 0
    # IDSRef, IDSBracket: non-stroke nodes
    return 0


def main():
    db_path = Path(__file__).resolve().parent.parent / "ids" / "ids_lv0.txt"
    db = load_ids(str(db_path))

    # Parse raw lines to get (char, [IDSExpr]) pairs
    from idsparser.parser import parse_ids_text

    raw_text = db_path.read_text("utf-8")
    entries = parse_ids_text(raw_text)

    counts: list[tuple[str, int]] = []  # (char, stroke_count)
    errors: list[str] = []

    for char, exprs in entries:
        if not exprs:
            errors.append(f"{char}: no expressions")
            continue

        # Determine the base variant key from the first expression
        first = exprs[0]
        base_key = char + (first.suffix if first.suffix else "*")

        # Try base key first, then fall back to first expression
        resolved_trees = db.resolve(base_key)
        if not resolved_trees:
            # Fallback: try the first expr's key
            errors.append(f"{char} ({base_key}): no resolution")
            continue

        # Use the first resolution tree
        tree = resolved_trees[0]
        n = count_strokes(tree, db)
        if n == 0:
            errors.append(f"{char}: zero strokes (tree={tree})")
            continue

        counts.append((char, n))

    if not counts:
        print("No stroke counts computed!")
        return

    # Statistics
    values = [c for _, c in counts]
    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / n
    std_dev = math.sqrt(variance)

    # Summary
    min_c = min(counts, key=lambda x: x[1])
    max_c = max(counts, key=lambda x: x[1])

    print(f"Total characters: {n}")
    print(f"Mean strokes:     {mean:.4f}")
    print(f"Std deviation:    {std_dev:.4f}")
    print(f"Variance:         {variance:.4f}")
    print(f"Min strokes:      {min_c[1]} ({min_c[0]})")
    print(f"Max strokes:      {max_c[1]} ({max_c[0]})")
    print()

    # Distribution histogram (by stroke count)
    from collections import Counter

    dist = Counter(values)
    print("Stroke count distribution:")
    for sc in sorted(dist):
        bar = "â–? * (dist[sc] // 200)
        print(f"  {sc:3d}: {dist[sc]:6d} {bar}")
    print()

    if errors:
        print(f"Errors ({len(errors)}):")
        for e in errors[:20]:
            print(f"  {e}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")

    # Save to file
    out_path = Path(__file__).resolve().parent / "stroke_counts.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# stroke_count from ids_lv0.txt\n")
        f.write(f"# total={n}  mean={mean:.4f}  std={std_dev:.4f}\n")
        for char, sc in sorted(counts, key=lambda x: x[0]):
            f.write(f"{char}\t{sc}\n")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
