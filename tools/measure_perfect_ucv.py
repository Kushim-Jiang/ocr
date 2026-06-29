"""Measure match rate with the new perfect UCV."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.normalize_lv1 import normalise_text

ROOT = Path(__file__).resolve().parent.parent / "ids"


def _split_expr(expr: str) -> tuple[str, str]:
    """Split ``TREE(SUF)`` into ``(tree, suffix)``."""
    if expr.endswith(")") and "(" in expr:
        paren = expr.rindex("(")
        return expr[:paren], expr[paren + 1 : -1]
    return expr, ""


# Read reference
ref = {}
for line in (ROOT / "ids_lv1.txt").read_text("utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("\t")
    if len(parts) < 2:
        continue
    ref[parts[0]] = parts[1:]

# Normalize
lv0_text = (ROOT / "ids_lv0.txt").read_text("utf-8")
norm = normalise_text(lv0_text)

exact = suffix_ok = total = 0
for line in norm.splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("\t")
    ch = parts[0]
    if ch not in ref:
        continue
    total += 1
    got = parts[1:]
    r = ref[ch]
    if got == r:
        exact += 1
    else:
        # Compare by tree part only
        got_trees = tuple(_split_expr(g)[0] for g in got)
        r_trees = tuple(_split_expr(g)[0] for g in r)
        if got_trees == r_trees:
            suffix_ok += 1

print(f"Total: {total}")
print(f"Exact match: {exact} ({exact / total * 100:.1f}%)")
print(f"Suffix-order only: {suffix_ok} ({suffix_ok / total * 100:.1f}%)")
print(f"Match + suffix: {(exact + suffix_ok) / total * 100:.1f}%")
print(f"Still wrong: {total - exact - suffix_ok}")
