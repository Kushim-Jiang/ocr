"""Build recursive character-level ("rec") compact labels.

`build_compact.py` stops at one level: a part is either named from the
inventory or its *fully stroke-resolved* label is spliced in.  That leaves no
middle move, which is exactly the move GlyphStudio uses on WS2024: when a part
is outside its 3,176-character alphabet it decomposes that part into known
components, recursively, and only falls back to a stroke program when the
dictionary has no path.

This builder adds that middle move.  A leaf is

  1. kept when its unit is in the vocabulary,
  2. otherwise expanded through ``ids/ids_lv1.txt`` and rebuilt recursively,
  3. otherwise replaced by the stroke label it has in the training data,
  4. otherwise left alone (and counted as unreachable).

The vocabulary is unchanged, so a checkpoint can be fine-tuned directly.

Outputs:
  data_codecharts/labels_<tag>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REPO = Path(r"D:\Github\ocr")
sys.path.insert(0, str(REPO))

from idsparser.parser import (  # noqa: E402
    IDSBracket, IDSComposite, IDSLeaf, IDSPrimitive, IDSRef, parse_node,
)

VOCAB = REPO / "temp/gen/compact_vocab.txt"
LABELS = REPO / "data_codecharts/labels_c150.jsonl"
LV1 = REPO / "ids/ids_lv1.txt"


def leaf_units(path: Path) -> set[str]:
    out: set[str] = set()
    for tok in path.read_text(encoding="utf-8").splitlines():
        if not tok:
            continue
        try:
            n = parse_node(tok)
        except Exception:
            continue
        if isinstance(n, IDSLeaf):
            out.add(n.char + (n.suffix or ""))
    return out


def lv1_paths(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) > 1 and p[1].strip():
            out[p[0]] = p[1].split(";")[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="rec")
    ap.add_argument("--vocab", type=Path, default=VOCAB)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--rewrite-labels", type=Path, default=None,
                    help="rewrite every ids in this label file instead of decomposing "
                         "each row's `composed` character through lv1")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-depth", type=int, default=10)
    args = ap.parse_args()

    inventory = leaf_units(args.vocab)
    base = {u[0] for u in inventory}
    lv1 = lv1_paths(LV1)
    source = args.rewrite_labels or args.labels
    rows = [json.loads(line) for line in
            source.read_text(encoding="utf-8").splitlines() if line]
    print(f"rows {len(rows)}  inventory {len(inventory)} units ({len(base)} base chars)  "
          f"lv1 {len(lv1)} entries  mode="
          f"{'rewrite' if args.rewrite_labels else 'decompose'}")

    # Fallback stroke labels always come from the codechart corpus: a synthetic
    # rewrite has no character of its own, and ``composed`` there is an operator.
    stroke_of: dict[str, str] = {}
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        if len(r.get("composed") or "") == 1:
            stroke_of.setdefault(r["composed"], r["ids"])

    stats = Counter()
    max_depth = 0

    def rebuild(node, seen: frozenset[str], depth: int) -> str:
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        if isinstance(node, IDSComposite):
            return node.operator + "".join(
                rebuild(k, seen, depth + 1) for k in node.children
            )
        if isinstance(node, IDSLeaf):
            unit = node.char + (node.suffix or "")
            if unit in inventory:
                stats["named"] += 1
                return str(node)
            if node.suffix and node.char in base:
                # The variant suffix is not in the vocabulary, but its base is.
                stats["suffix_dropped"] += 1
                return node.char
            if node.char in lv1 and node.char not in seen and depth < args.max_depth:
                try:
                    inner = parse_node(lv1[node.char])
                except Exception:
                    inner = None
                if inner is not None:
                    stats["expanded"] += 1
                    return rebuild(inner, seen | {node.char}, depth)
            st = stroke_of.get(node.char)
            if st:
                stats["stroked"] += 1
                return st
            stats["unreachable"] += 1
            return str(node)
        if isinstance(node, (IDSPrimitive, IDSRef, IDSBracket)):
            return str(node)
        return str(node)

    out = []
    changed = 0
    for r in rows:
        s = r["ids"] if args.rewrite_labels else lv1.get(r["composed"])
        if not s:
            stats["no_lv1"] += 1
            continue
        try:
            text = rebuild(parse_node(s), frozenset(), 0)
        except Exception:
            stats["parse_error"] += 1
            continue
        if text != r["ids"]:
            changed += 1
        out.append({"file": r["file"], "ids": text, "composed": r.get("composed", "")})

    path = args.out or (REPO / "data_codecharts" / f"labels_{args.tag}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n",
                    encoding="utf-8")
    print(f"rows written {len(out)}  changed {changed}  max depth {max_depth}")
    print("leaf outcomes:", dict(stats))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
