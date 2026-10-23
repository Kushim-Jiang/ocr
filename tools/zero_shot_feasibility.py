"""Feasibility check for zero-shot recognition of a held-out CJK block.

Question: if we train on Basic..Ext I, can a *compositional* model in principle
recognise Ext J characters?  That requires their components to be covered by
the training blocks.

Reports
-------
1. how many characters / images each block contributes;
2. for every held-out character, whether its IDS tree bottoms out in
   components that the training blocks contain (recursively);
3. the same, but allowing one extra decomposition level (i.e. a component the
   model has never seen can still be *composed* from seen sub-components).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids
from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, IDSRef, parse_node

BLOCKS = [
    ("Basic", 0x4E00, 0x9FFF),
    ("ExtA", 0x3400, 0x4DBF),
    ("ExtB", 0x20000, 0x2A6DF),
    ("ExtC", 0x2A700, 0x2B73F),
    ("ExtD", 0x2B740, 0x2B81F),
    ("ExtE", 0x2B820, 0x2CEAF),
    ("ExtF", 0x2CEB0, 0x2EBEF),
    ("ExtI", 0x2EBF0, 0x2EE5F),
    ("ExtJ", 0x323B0, 0x3347F),
    ("Compat", 0xF900, 0xFAFF),
]


def block_of(ch: str) -> str:
    cp = ord(ch)
    for name, lo, hi in BLOCKS:
        if lo <= cp <= hi:
            return name
    if 0x2F800 <= cp <= 0x2FA1F:
        return "CompatSupp"
    return "other"


def leaves(node, out: list[str]) -> None:
    if isinstance(node, IDSLeaf):
        out.append(node.char)
    elif isinstance(node, IDSComposite):
        for c in node.children:
            leaves(c, out)


def main() -> None:
    labels = Path("data_codecharts/labels.jsonl")
    rows = [json.loads(ln) for ln in labels.read_text(encoding="utf-8").splitlines() if ln]

    per_block = Counter()
    for e in rows:
        per_block[block_of(e["composed"])] += 1
    print("images per block:")
    for name, _, _ in BLOCKS + [("CompatSupp", 0, 0), ("other", 0, 0)]:
        if per_block.get(name):
            print(f"  {name:11s} {per_block[name]:7d}")

    train_chars = {e["composed"] for e in rows if block_of(e["composed"]) != "ExtJ"}
    held = [e for e in rows if block_of(e["composed"]) == "ExtJ"]
    print(f"\ntrain characters: {len(train_chars)}   held-out ExtJ images: {len(held)}")
    if not held:
        return

    db = load_ids("ids/ids_lv0.txt")

    def can_compose(ch: str, budget: int, seen: set[str]) -> bool:
        """True if *ch* is in the training set, or all its leaves are composable."""
        if ch in train_chars:
            return True
        if budget <= 0 or ch in seen:
            return False
        exprs = db.get(ch + "*") or db.get(ch + ".") or db.get(ch + "S")
        if not exprs:
            return False
        for expr in exprs:
            ls: list[str] = []
            leaves(expr.node, ls)
            if ls and all(can_compose(c, budget - 1, seen | {ch}) for c in ls):
                return True
        return False

    direct = deep = 0
    missing = Counter()
    for e in held:
        ls: list[str] = []
        try:
            leaves(parse_node(e["ids"]), ls)
        except Exception:  # noqa: BLE001
            continue
        unknown = [c for c in ls if c not in train_chars]
        if not unknown:
            direct += 1
        elif all(can_compose(c, 2, set()) for c in unknown):
            deep += 1
        else:
            missing.update(c for c in unknown if not can_compose(c, 2, set()))

    n = len(held)
    print(f"\nExtJ characters whose components are ALL in the training blocks : {direct}/{n} ({100*direct/n:.1f}%)")
    print(f"  ... plus those reachable one decomposition level deeper       : {(direct+deep)}/{n} ({100*(direct+deep)/n:.1f}%)")
    print(f"  not composable from seen characters at all                   : {n-direct-deep}/{n}")
    print(f"\nmost frequent unseen components ({len(missing)} distinct):")
    for ch, c in missing.most_common(25):
        in_db = "db" if (db.get(ch + "*") or db.get(ch + ".")) else "NO-ID"
        print(f"  {ch}  {c:4d}  {in_db}")


if __name__ == "__main__":
    main()
