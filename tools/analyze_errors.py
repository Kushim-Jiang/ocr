"""Analyze remaining mismatches with perfect UCV."""

import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.normalize_lv1 import normalise_text

ROOT = Path(__file__).resolve().parent.parent / "ids"


def _split_expr(expr: str) -> tuple[str, str]:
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

cat_counter = Counter()
errors = []
for line in norm.splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("\t")
    ch = parts[0]
    if ch not in ref:
        continue
    got = parts[1:]
    r = ref[ch]
    if got == r:
        continue

    got_t = tuple(_split_expr(g)[0] for g in got)
    r_t = tuple(_split_expr(g)[0] for g in r)

    if got_t == r_t:
        cat_counter["suffix_order_only"] += 1
    elif len(got) != len(r):
        cat_counter["column_count"] += 1
    elif got_t != r_t:
        cat_counter["tree_diff"] += 1
    else:
        cat_counter["other"] += 1

    if len(errors) < 50 and got_t != r_t:
        errors.append((ch, got, r, got_t, r_t))

print("Error categories:", flush=True)
for cat, cnt in cat_counter.most_common():
    print(f"  {cat}: {cnt}", flush=True)

print(
    f"\nStructural errors (excluding suffix-only): {sum(cat_counter.values()) - cat_counter.get('suffix_order_only', 0)}",
    flush=True,
)
print(f"\nFirst 50 structural mismatches:", flush=True)
for i, (ch, got, r, gt, rt) in enumerate(errors[:50], 1):
    if len(got) != len(r):
        tag = "列数"
    else:
        tag = "树"
    print(f"", flush=True)
    print(f"  {i:2d}. [{tag}] {ch}", flush=True)
    print(f"       got: {'; '.join(got)}", flush=True)
    print(f"       ref: {'; '.join(r)}", flush=True)
