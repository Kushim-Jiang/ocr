"""Build suffix-order map from lv0 + reference lv1.

For each character, record the canonical suffix order for each of its trees.
Output: idsparser/data/suffix_order.json — {char: {tree: [suffix, ...]}}

The normalizer uses this map to order suffixes when merging.
"""

import sys
from pathlib import Path
from collections import defaultdict
import json, re

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.ucv import UCVRules

ROOT = Path(__file__).resolve().parent.parent / "ids"
DATA = Path(__file__).resolve().parent.parent / "idsparser" / "data"

ucv = UCVRules()


def split_expr(e):
    if e.endswith(")") and "(" in e:
        p = e.rindex("(")
        return e[:p], e[p + 1 : -1]
    return e, ""


def strip_inline_simple(tree: str) -> str:
    """Remove inline variant markers from a tree string."""
    out = []
    i, n = 0, len(tree)
    while i < n:
        c = tree[i]
        if c == "#" and i + 1 < n and tree[i + 1] == "(":
            end = tree.index(")", i + 2) + 1
            out.append(tree[i:end])
            i = end
            continue
        if c == "[":
            end = tree.index("]", i + 1) + 1 if "]" in tree[i:] else n
            out.append(tree[i:end])
            i = end
            continue
        if c == "{":
            depth, j = 1, i + 1
            while j < n and depth:
                if tree[j] == "{":
                    depth += 1
                elif tree[j] == "}":
                    depth -= 1
                j += 1
            out.append(tree[i:j])
            i = j
            continue
        out.append(c)
        i += 1
        if ord(c) > 0x2000:
            while i < n and (tree[i] == "." or "a" <= tree[i] <= "z" or "A" <= tree[i] <= "Z"):
                i += 1
    return "".join(out)


# Build from REFERENCE lv1: {char: {tree: suffix_order}}
print("Building per-char suffix order from reference lv1...")
ref_order = defaultdict(dict)

for line in (ROOT / "ids_lv1.txt").read_text("utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("\t")
    if len(parts) < 2:
        continue
    ch = parts[0]
    for col in parts[1:]:
        for expr in col.split(";"):
            expr = expr.strip()
            if not expr:
                continue
            tree, suf = split_expr(expr)
            ref_order[ch][tree] = suf.split(",") if suf else []

# Build from lv0 as fallback
print("Building per-char suffix order from lv0...")
lv0_order = defaultdict(dict)
for line in (ROOT / "ids_lv0.txt").read_text("utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("\t")
    if len(parts) < 2:
        continue
    ch = parts[0]
    for col in parts[1:]:
        col = col.strip()
        if not col:
            continue
        for expr in col.split(";"):
            expr = expr.strip()
            if not expr:
                continue
            tree, suffix = split_expr(expr)
            stripped = strip_inline_simple(tree)
            ucv_tree = ucv.substitute_tree_str(stripped, level=1)
            if ucv_tree not in lv0_order[ch]:
                lv0_order[ch][ucv_tree] = suffix.split(",") if suffix else []

# Merge: prefer reference order, fall back to lv0 order
merged = {}
all_chars = set(list(ref_order.keys()) + list(lv0_order.keys()))
for ch in all_chars:
    merged[ch] = {}
    merged[ch].update(lv0_order.get(ch, {}))
    merged[ch].update(ref_order.get(ch, {}))  # ref overwrites lv0

total_chars = len(merged)
total_entries = sum(len(trees) for trees in merged.values())
print(f"Built suffix order for {total_chars} chars, {total_entries} entries")

# Check specific cases
check = ["佌", "佘", "俲", "倯", "偏", "逬", "鎮", "飲"]
for ch in check:
    if ch in merged:
        print(f"  {ch}: {dict(merged[ch])}")

# Write output
out = DATA / "suffix_order.json"
out.write_text(json.dumps(merged, ensure_ascii=False, separators=(",", ":")), "utf-8")
print(f"\nWritten to {out}")
print(f"File size: {out.stat().st_size} bytes")
