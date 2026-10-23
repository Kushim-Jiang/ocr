"""Add equivalent-target alternatives to a label file (multi-reference training).

A character has several equally correct IDS renderings (re-association,
ternary→binary, different component granularity).  Fixing one of them as the
sole training target penalises the rest — measured at 35.8% of characters
having more than one strict re-association, median 3 for glyphs with 8 leaves.

This writes ``targets: [...]`` next to ``ids``; the dataset then samples one at
random per epoch, which is the cheap approximation of the marginal likelihood
    -log  sum_{t in T(x)} p(t).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import parse_node
from tools.count_equivalent_targets import variants


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--out", default="labels_c150_multi.jsonl")
    ap.add_argument("--variants", type=int, default=4, help="Alternatives to keep per character")
    ap.add_argument("--cap", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.data_root)
    rows = [json.loads(ln) for ln in (root / args.labels).read_text(encoding="utf-8").splitlines() if ln]
    rng = random.Random(args.seed)

    cache: dict[str, list[str]] = {}
    out_rows = []
    n_multi = 0
    for e in rows:
        ids = e["ids"]
        if ids not in cache:
            alts = sorted(variants(parse_node(ids), cap=args.cap))
            rng.shuffle(alts)
            cache[ids] = alts
        alt = cache[ids]
        chosen = [ids] + [a for a in alt if a != ids][: max(0, args.variants - 1)]
        if len(chosen) > 1:
            n_multi += 1
        out_rows.append({"file": e["file"], "ids": ids, "targets": chosen, "composed": e.get("composed")})

    out = root / args.out
    with open(out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out_rows)} rows, {n_multi} with alternative targets -> {out}")


if __name__ == "__main__":
    main()
