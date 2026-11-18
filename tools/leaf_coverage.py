"""How much of the holdout is made of leaves the training labels never show?

Every remaining error is a reading error, and the two candidate causes are different:
unfamiliar *shapes* (leaves that never occur in training, so the model has to
generalise their appearance from the font corpus) or unfamiliar *arrangements* (all
leaves known, tree wrong).  Counting the first bounds what more data would buy.

    python -m tools.leaf_coverage
"""

from __future__ import annotations

import collections
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OPS = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻")


def atoms(s: str) -> list[str]:
    out, i = [], 0
    while i < len(s):
        if s[i] == "#":
            j = s.find(")", i)
            out.append(s[i : j + 1])
            i = j + 1
            continue
        if s[i] == "[":
            j = s.find("]", i)
            j = len(s) - 1 if j < 0 else j
            out.append(s[i : j + 1])
            i = j + 1
            continue
        j = i + 1
        out.append(s[i:j])
        i = j
    return out


def leaves(s: str) -> list[str]:
    return [a for a in atoms(s) if a not in OPS]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    train = collections.Counter()
    for line in io.open("data_hi/labels_c150.jsonl", encoding="utf-8"):
        if line.strip():
            train.update(leaves(json.loads(line)["ids"]))
    print(f"training leaves: {len(train)} distinct, "
          f"{sum(train.values())} tokens over 267,571 labels")

    hold = [json.loads(l)["ids"] for l in io.open("data_codecharts/labels_extj.jsonl",
                                                  encoding="utf-8") if l.strip()]
    unseen_rows = 0
    unseen_tokens = total_tokens = 0
    unseen_counts = collections.Counter()
    for s in hold:
        ls = leaves(s)
        total_tokens += len(ls)
        miss = [x for x in ls if x not in train]
        unseen_tokens += len(miss)
        unseen_counts.update(miss)
        unseen_rows += bool(miss)
    n = len(hold)
    print(f"holdout: {n} rows, {total_tokens} leaf tokens ({total_tokens / n:.1f} per row)")
    print(f"  rows with >=1 unseen leaf: {unseen_rows} ({unseen_rows / n:.1%})")
    print(f"  unseen leaf tokens: {unseen_tokens} ({unseen_tokens / total_tokens:.2%})")
    print(f"  distinct unseen leaves: {len(unseen_counts)}")
    for leaf, c in unseen_counts.most_common(10):
        print(f"    {leaf!r} x{c}")


if __name__ == "__main__":
    main()
