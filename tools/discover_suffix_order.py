"""Discover suffix ordering from reference lv1 data."""

import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent / "ids"


def split_expr(expr: str) -> tuple[str, str]:
    if expr.endswith(")") and "(" in expr:
        paren = expr.rindex("(")
        return expr[:paren], expr[paren + 1 : -1]
    return expr, ""


# Collect all suffix sequences from reference lv1
seen = Counter()
order_votes = Counter()

for line in (ROOT / "ids_lv1.txt").read_text("utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("\t")
    if len(parts) < 2:
        continue
    for col in parts[1:]:
        for expr in col.split(";"):
            expr = expr.strip()
            if not expr:
                continue
            tree, suf = split_expr(expr)
            if not suf:
                continue
            parts = suf.split(",")
            seen[tuple(parts)] += 1
            for i in range(len(parts)):
                for j in range(i + 1, len(parts)):
                    if parts[i] != parts[j]:
                        order_votes[(parts[i], parts[j])] += 1

total_seqs = sum(seen.values())
print(f"Total suffix sequences seen: {total_seqs}")
print(f"Unique sequences: {len(seen)}")
print()

# Top sequences
print("Top 30 suffix sequences:")
for seq, cnt in seen.most_common(30):
    print(f"  {','.join(seq):20s} × {cnt:5d}")
print()

# Common uppercase letters
common = {".", "H", "J", "K", "P", "Q", "T", "V"}
print("Pairwise order among common suffixes (.,H,J,K,P,Q,T,V):")
print(f"  {'':>4s}", end="")
for b in sorted(common - {"."}):
    print(f" {b:>4s}", end="")
print()
for a in sorted(common - {"."}):
    print(f"  {a:>4s}", end="")
    for b in sorted(common - {"."}):
        fwd = order_votes.get((a, b), 0)
        rev = order_votes.get((b, a), 0)
        if a == b:
            print(f"  {'—':>4s}", end="")
        elif fwd > rev:
            print(f"  {fwd:>4d}", end="")
        elif rev > fwd:
            print(f" -{rev:>4d}", end="")
        else:
            print(f"  {'=':>4s}", end="")
    print()
print()

# Net pairwise score among common suffixes
net: dict[str, int] = defaultdict(int)
for (a, b), cnt in order_votes.items():
    net[a] += cnt
    net[b] -= cnt

common_ordered = sorted(common, key=lambda x: -net.get(x, 0))
print(f"Derived order (common suffixes only):")
print(f"  {', '.join(common_ordered)}")
print()

# For comparison: count usage frequency of each suffix
freq = Counter()
for seq, cnt in seen.items():
    for s in seq:
        if s in common:
            freq[s] += cnt
print("Usage frequency:")
for s, cnt in freq.most_common():
    print(f"  {s}: {cnt}")

# Also check: does the order correlate with frequency?
print()
print("Order vs frequency:")
for s in common_ordered:
    print(f"  {s}: rank {common_ordered.index(s)+1}, freq {freq.get(s, 0)}")
