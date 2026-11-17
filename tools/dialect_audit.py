"""Dialect audit: which bracket/operator patterns do the gold labels actually use?

The failure analysis of the best model showed 419 of 1,258 misses are a single leaf
swap where the gold has one `#(...)` stroke program and the prediction has an
operator applied to a bracketed chain.  If the gold dialect *never* writes that
pattern, the grammar can forbid it outright -- a free win.  This script measures that
on the training labels and on a prediction dump.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

OPS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"
PAT_OP_BRACKET = re.compile("([" + OPS + r"])\[")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data_hi/labels_c150.jsonl")
    ap.add_argument("--dump", default="temp/gen/vitcc2.full.json")
    args = ap.parse_args()

    gold = collections.Counter()
    n = has_bracket = 0
    for line in Path(args.labels).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        s = json.loads(line)["ids"]
        n += 1
        if "[" in s:
            has_bracket += 1
        for m in PAT_OP_BRACKET.finditer(s):
            gold[m.group(1)] += 1
    print(f"gold: {n} rows, {has_bracket} contain a bracket, op-then-bracket {dict(gold)}")

    data = json.loads(Path(args.dump).read_text(encoding="utf-8"))
    pred = collections.Counter()
    rows = 0
    for r in data:
        hit = PAT_OP_BRACKET.findall(r.get("pred", ""))
        if hit:
            rows += 1
        for op in hit:
            pred[op] += 1
    print(f"pred: {len(data)} rows, {rows} contain op-then-bracket, {dict(pred)}")


if __name__ == "__main__":
    main()
