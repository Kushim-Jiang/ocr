"""Count strictly-equivalent IDS renderings of a character.

Only equivalences that keep every visual part and every operator are counted
(these are the ones this project's ``_tree_similarity`` already defines as
equivalent):

* same-operator re-association   ⿰A⿰BC  ≡  ⿰⿰ABC   (and for ⿱ etc.)
* ternary → binary expansion      ⿲ABC   ≡  ⿰A⿰BC

Not counted: swapping one operator for a "similar" one (⿰ vs ⿷), or trading a
component for its stroke decomposition — those are arguably different answers.

If even the strict count is large, training against a single string is
punishing correct predictions.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, IDSRef, parse_node

CAP = 4096
TERNARY = {"⿲": "⿰", "⿳": "⿱"}


def render(node) -> str:
    if isinstance(node, IDSLeaf):
        return node.char
    if isinstance(node, IDSComposite):
        r = node.operator
        if node.bracket_param:
            r += f"[{node.bracket_param}]"
        return r + "".join(render(c) for c in node.children)
    if isinstance(node, IDSPrimitive):
        return f"#({node.params})"
    if isinstance(node, IDSRef):
        return f"{{{node.ref}}}"
    return str(node)


def combine(items: list[str], op: str, out: set[str], cap: int) -> None:
    """All binary re-associations of *items* under *op* (Catalan number)."""
    if len(items) == 1:
        out.add(items[0])
        return
    for k in range(1, len(items)):
        left: set[str] = set()
        right: set[str] = set()
        combine(items[:k], op, left, cap)
        combine(items[k:], op, right, cap)
        for l in left:
            for r in right:
                out.add(op + l + r)
                if len(out) >= cap:
                    return


def variants(node, cap: int = CAP) -> set[str]:
    if not isinstance(node, IDSComposite):
        return {render(node)}

    if node.operator in TERNARY and len(node.children) == 3:
        op = TERNARY[node.operator]
        kids = [variants(c, cap) for c in node.children]
        out: set[str] = set()
        for a in kids[0]:
            for b in kids[1]:
                for c in kids[2]:
                    out.add(op + a + op + b + c)
                    out.add(op + op + a + b + c)
                    if len(out) >= cap:
                        return out
        return out

    op = node.operator
    if len(node.children) < 2:
        return {render(node)}

    def flatten(n) -> list:
        if isinstance(n, IDSComposite) and n.operator == op and not n.bracket_param and len(n.children) >= 2:
            acc = []
            for c in n.children:
                acc.extend(flatten(c))
            return acc
        return [n]

    parts = list(node.children) if node.bracket_param else flatten(node)
    child_sets = [variants(p, cap) for p in parts]
    out = set()
    for combo in _product(child_sets):
        combine(list(combo), op, out, cap)
        if len(out) >= cap:
            break
    return out


def _product(sets):
    if not sets:
        yield ()
        return
    for item in sets[0]:
        for rest in _product(sets[1:]):
            yield (item,) + rest


def _walk_leaves(node):
    if isinstance(node, (IDSLeaf, IDSPrimitive, IDSRef)):
        yield node
    elif isinstance(node, IDSComposite):
        for c in node.children:
            yield from _walk_leaves(c)


def main() -> None:
    rows = [json.loads(l) for l in open("data_codecharts/labels_canon.jsonl", encoding="utf-8") if l.strip()]
    random.Random(0).shuffle(rows)
    sample = rows[:500]

    counts = []
    by_len = {}
    for e in sample:
        node = parse_node(e["ids"])
        n = len(variants(node))
        counts.append(n)
        leaves = sum(1 for _ in _walk_leaves(node))
        by_len.setdefault(leaves, []).append(n)

    s = sorted(counts)
    print(f"{len(sample)} characters sampled\n")
    print("strictly equivalent renderings per character:")
    print(
        f"  mean {statistics.mean(counts):.2f}   median {statistics.median(counts)}   "
        f"p90 {s[int(len(s)*0.9)]}   max {max(s)}   >1: {100*sum(1 for x in counts if x>1)/len(counts):.1f}%"
    )
    print(f"  at cap ({CAP}): {sum(1 for x in counts if x >= CAP)}")
    print("\nby number of leaves:")
    for k in sorted(by_len):
        v = by_len[k]
        if len(v) >= 3:
            print(f"  {k:2d} leaves: n={len(v):3d}  median {statistics.median(v):6.0f}  max {max(v)}")

    print("\nexamples:")
    for e in sample[:4]:
        node = parse_node(e["ids"])
        v = sorted(variants(node))
        print(f"  {e['composed']}  {len(v):5d}  {v[0][:70]}")
        if len(v) > 1:
            print(f"                 {v[-1][:70]}")


if __name__ == "__main__":
    main()
