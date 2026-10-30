"""Which style families did a change help? Compare two prediction dumps.

A single aggregate number cannot tell a rebalancing run apart from one that just
trained longer, and a distribution shift is not the same thing as being able to
sample your way out of it: `style1` gave `V` 4.5x more sampling and moved it 0.6
points while `B` at 8x *lost* 2.1. This prints the per-family table for two dumps
over the same rows, so a claimed mechanism can be checked family by family.

Both dumps must come from `tools/error_taxonomy.py --dump` (they carry `file`,
`pred` and `gold`).

Usage::

    python -m tools.per_style_cmp temp/gen/tax600_s2k.jsonl temp/gen/tax600_style1.jsonl
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer
from tools.target_set import same_glyph, token_equal
from tools.train_gen import style_tag

DEFAULT_VOCAB = Path("temp/gen/s1_vocab.txt")


def load(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line
    ]


def per_style(rows: list[dict], tok: IDSTokenizer) -> dict[str, list[int]]:
    """``style -> [n, glyph-correct, either-correct]``."""
    agg: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        st = style_tag(r["file"])
        glyph = r["pred"] == r["gold"] or same_glyph(r["pred"], r["gold"])
        either = glyph or token_equal(tok, r["pred"], r["gold"])
        agg[st][0] += 1
        agg[st][1] += glyph
        agg[st][2] += either
    return agg


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: python -m tools.per_style_cmp A.jsonl B.jsonl")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tok = IDSTokenizer.load_vocab(DEFAULT_VOCAB)
    a, b = per_style(load(sys.argv[1]), tok), per_style(load(sys.argv[2]), tok)
    print(f"{'style':6s} {'n':>4s} | {'A':>6s} {'B':>7s} {'diff':>6s} | {'A raw':>8s} {'B raw':>8s}")
    for st in sorted(a, key=lambda k: -a[k][0]):
        n, g1, e1 = a[st]
        _, g2, e2 = b[st]
        print(f"{st:6s} {n:4d} | {e1 / n:6.3f} {e2 / n:7.3f} {(e2 - e1) / n:+6.3f} | "
              f"{g1 / n:8.3f} {g2 / n:8.3f}")
    na = sum(x[0] for x in a.values())
    nb = sum(x[0] for x in b.values())
    print(f"either  A {sum(x[2] for x in a.values()) / na:.4f}  "
          f"B {sum(x[2] for x in b.values()) / nb:.4f}")
    print(f"raw     A {sum(x[1] for x in a.values()) / na:.4f}  "
          f"B {sum(x[1] for x in b.values()) / nb:.4f}")


if __name__ == "__main__":
    main()
