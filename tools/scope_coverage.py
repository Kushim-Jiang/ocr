"""What fraction of a holdout can a system's declared scope even express?

Two image->IDS systems can publish the same-looking accuracy on different
subsets. `ocr_ids` declares "root in ⿰⿱⿲⿳ and every child terminal"; on this
repo's Ext J that is **1.3%** of the rows. A one-level model of any kind covers
1.5%. So a number from a narrow-scope system cannot be compared with a number
from a system that recurses to primitives -- before looking at model quality, the
denominators differ by two orders of magnitude.

This reports, for a label file:

``parseable``    the label parses as a prefix IDS tree at all
``flat``         root in ⿰⿱⿲⿳ and every child terminal (the `ocr_ids` scope)
``depth1``       depth 1 under *any* operator (a strictly one-level model)
``depth<=N``     a recursion budget of N levels
``char_leaves``  every leaf is a single character -- the labels a
                 character-vocabulary writer can be literally exact on. Its
                 complement is the pressure that pushes a model toward stroke
                 programs or toward an approximate answer.

Usage::

    python -m tools.scope_coverage --labels data_codecharts/labels_extj.jsonl
    python -m tools.scope_coverage --labels ... --depth 2 3 4
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Every operator this project can parse; arity follows Unicode chapter 18.
UNARY = frozenset({"⿾", "⿿", "〾"})
TERNARY = frozenset({"⿲", "⿳"})
OPERATORS = frozenset("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿〾㇯")
FLAT_ROOTS = frozenset({"⿰", "⿱", "⿲", "⿳"})


def arity(token: str) -> int:
    if token in UNARY:
        return 1
    if token in TERNARY:
        return 3
    return 2


def tokens(text: str) -> list[str]:
    """Split an IDS into atomic tokens: one per character, with ``#(...)`` and ``[...]`` kept whole."""
    out: list[str] = []
    at, text = 0, text.strip()
    while at < len(text):
        char = text[at]
        if char == "#" and at + 1 < len(text) and text[at + 1] == "(":
            depth, end = 0, at + 1
            while end < len(text):
                depth += text[end] == "("
                depth -= text[end] == ")"
                end += 1
                if depth == 0:
                    break
            out.append(text[at:end])
            at = end
            continue
        if char == "[":
            end = text.find("]", at)
            end = len(text) if end < 0 else end + 1
            out.append(text[at:end])
            at = end
            continue
        if char in OPERATORS and at + 1 < len(text) and text[at + 1] == "[":
            end = text.find("]", at)
            end = len(text) if end < 0 else end + 1
            out.append(text[at:end])
            at = end
            continue
        out.append(char)
        at += 1
    return out


def parse(text: str):
    """``(root_token, children)`` for a well-formed prefix tree, else ``None``."""
    toks = tokens(text)
    pos = 0

    def walk():
        nonlocal pos
        if pos >= len(toks):
            raise ValueError
        token = toks[pos]
        pos += 1
        if token[0] not in OPERATORS:
            return (token, ())
        return (token, tuple(walk() for _ in range(arity(token[0]))))

    try:
        node = walk()
    except (ValueError, RecursionError):
        return None
    return node if pos == len(toks) else None


def height(node) -> int:
    """Number of operator levels; a bare leaf is 0."""
    return 0 if not node[1] else 1 + max(height(child) for child in node[1])


def flat(node) -> bool:
    return bool(node) and node[0][0] in FLAT_ROOTS and all(not child[1] for child in node[1])


def char_leaves(node) -> bool:
    if not node:
        return False
    if not node[1]:
        return len(node[0]) == 1
    return all(char_leaves(child) for child in node[1])


def analyse(rows: list[dict], depths: list[int]) -> dict:
    n = len(rows)
    trees = [parse(row.get("ids") or "") for row in rows]
    good = [node for node in trees if node]
    roots = collections.Counter()
    for node in good:
        roots[node[0][0]] += 1
    result = {
        "rows": n,
        "parseable": len(good),
        "flat": sum(flat(node) for node in good),
        "depth1": sum(height(node) == 1 for node in good),
        "char_leaves": sum(char_leaves(node) for node in good),
        "by_depth": {d: sum(height(node) <= d for node in good) for d in depths},
        "roots": dict(roots.most_common()),
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", default="data_codecharts/labels_extj.jsonl")
    ap.add_argument("--depth", nargs="*", type=int, default=[2, 3, 4])
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = Path(args.labels)
    if not path.is_absolute():
        path = ROOT / path
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    r = analyse(rows, args.depth)
    n = r["rows"]

    def line(name: str, value: int, note: str = "") -> None:
        print(f"  {name:<44s} {value:6d}  {value / max(1, n):6.1%}  {note}")

    print(f"{path.name}: {n} rows")
    line("parseable as a prefix IDS tree", r["parseable"])
    line("flat ⿰⿱⿲⿳ with terminal children", r["flat"], "='ocr_ids' declared scope")
    line("depth 1 under any operator", r["depth1"], "=a strictly one-level model")
    for d, v in r["by_depth"].items():
        line(f"depth <= {d}", v)
    line("every leaf a single character", r["char_leaves"],
         "=literally writable by a character vocabulary")
    print("\nroot operator histogram: " + " ".join(f"{k}:{v}" for k, v in r["roots"].items()))


if __name__ == "__main__":
    main()
