"""Score every checkpoint dump in one table, so the best one is not chosen by memory.

Every `tools/eval_vs.py --out` file in `temp/gen` is a full 4,405-row run against the
same equivalence table; this walks them, recomputes `vs_char` / `vs_ids` from the
stored predictions (so a stale aggregate cannot sneak in), and prints them ordered by
`vs_ids`.

    python -m tools.dump_table
    python -m tools.dump_table --glob "temp/gen/*.full.json"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.structure import Normalizer  # noqa: E402

LABELS = Path("data_codecharts/labels_extj.jsonl")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="temp/gen/*.full.json")
    args = ap.parse_args()

    norm = Normalizer.with_labels(LABELS)
    rows = []
    for path in sorted(Path().glob(args.glob)):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data:
            continue
        n = len(data)
        c = sum(bool(norm.same(r["pred"], r["composed"])) for r in data if r.get("pred"))
        i = sum(bool(norm.same(r["pred"], r["gold"])) for r in data if r.get("pred"))
        any_i = sum(any(norm.same(t, r["gold"]) for t in (r.get("cands") or []) if t) for r in data)
        rows.append((path.stem, n, c / n, i / n, any_i / n))
    rows.sort(key=lambda r: -r[3])
    print(f"{'dump':26s}{'n':>6s}{'vs_char':>10s}{'vs_ids':>9s}{'any_ids':>9s}")
    for name, n, c, i, a in rows:
        print(f"{name:26s}{n:6d}{c:10.4f}{i:9.4f}{a:9.4f}")


if __name__ == "__main__":
    main()
