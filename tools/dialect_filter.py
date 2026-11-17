"""Drop beam candidates that use a bracket pattern the gold dialect never writes.

The failure analysis of the best checkpoint found that 419 of 1,258 misses are a
single leaf swap where the gold has one `#(...)` stroke program and the prediction
has an operator applied to a bracketed stroke chain (`⿸[…`, `⿷[…`, `⿰[…`).  Auditing
the training labels (`tools/dialect_audit.py`) shows that pattern is used by **no**
gold label except the two operators that legitimately take a chain (`⿻` 25,126,
`⿴` 15).  So for every other operator the decoder is emitting something the
reference dialect does not contain, and a candidate filter can only remove answers
that were already wrong.

This script measures that on existing dumps, which is free: no decoding, no GPU.

    python -m tools.dialect_filter --dump temp/gen/vitcc2.full.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.structure import Normalizer  # noqa: E402

OPS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"
ALLOWED = set("⿻⿴")  # the only operators the gold labels ever put before a bracket
BAD = re.compile("([" + OPS + r"])\[")


def violates(text: str) -> bool:
    return any(op not in ALLOWED for op in BAD.findall(text))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", nargs="+", required=True)
    ap.add_argument("--labels", default="data_codecharts/labels_extj.jsonl")
    args = ap.parse_args()

    norm = Normalizer.with_labels(Path(args.labels))
    print(f"{'dump':22s}{'n':>6s}{'rank1 char/ids':>18s}{'filtered char/ids':>20s}{'changed':>9s}")
    for spec in args.dump:
        data = json.loads(Path(spec).read_text(encoding="utf-8"))
        n = len(data)
        b_c = b_i = f_c = f_i = changed = 0
        for r in data:
            cands = [c for c in (r.get("cands") or [r.get("pred", "")]) if c]
            if not cands:
                continue
            base = cands[0]
            keep = [c for c in cands if not violates(c)]
            pick = keep[0] if keep else base
            changed += pick != base
            b_c += bool(norm.same(base, r["composed"]))
            b_i += bool(norm.same(base, r["gold"]))
            f_c += bool(norm.same(pick, r["composed"]))
            f_i += bool(norm.same(pick, r["gold"]))
        print(f"{Path(spec).stem:22s}{n:6d}{b_c / n:9.4f}/{b_i / n:8.4f}"
              f"{f_c / n:11.4f}/{f_i / n:8.4f}{changed / n:9.1%}")


if __name__ == "__main__":
    main()
