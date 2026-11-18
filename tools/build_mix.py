"""Concatenate label files into one training mix, with an optional font top-up.

`train_gen --mix-labels` takes a single file, so a run that wants charts (from
`--data-root`) plus several synthetic sources has to build that file first.  The rows
are shuffled once so an epoch does not see all of one corpus before another.

    python -m tools.build_mix --out temp/gen/mix_big3.jsonl \
        --labels data_compose_deep/labels.jsonl=200000 \
        --labels data_compose_p1/labels.jsonl=200000 \
        --fonts 200000 --seed 11
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def read(path: str, limit: int) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", action="append", default=[], help="path=N or path")
    ap.add_argument("--fonts", default="temp/gen/fonts_mix.jsonl")
    ap.add_argument("--font-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    parts: list[dict] = []
    for spec in args.labels:
        path, _, n = spec.partition("=")
        rows = read(path, int(n) if n else 0)
        parts.extend(rows)
        print(f"  {len(rows):7d} from {path}")
    if args.font_rows:
        rows = read(args.fonts, 0)
        random.Random(args.seed).shuffle(rows)
        parts.extend(rows[: args.font_rows])
        print(f"  {min(args.font_rows, len(rows)):7d} from {args.fonts}")
    random.Random(args.seed + 1).shuffle(parts)
    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in parts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(parts)} rows -> {args.out}")


if __name__ == "__main__":
    main()
