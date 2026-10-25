"""Cross-validate the IDS levels against each other.

``ids/ids_lv0.txt`` is the suffixed form (``树  ⿰木d对``), ``lv1``/``lv2`` are the
suffix-stripped forms, and each entry holds several decompositions separated by
``;``.  All three describe the *same* characters in the *same* convention, so they
are a 102k-pair ground-truth set for the equivalence relation the metric relies
on:

* the lv0 form of a character must be judged equivalent to its lv1 form;
* lv1 must agree with lv2;
* two *different* characters must not be judged equivalent.

What this check must NOT be used for is comparing the dataset labels against the
database.  The dataset resolves each character only as deep as the c150 component
set: ``王`` stays ``⿱一土`` (matches lv1 exactly), but ``烶`` has its right-hand
side flattened from the structural ``⿺廴𡈼`` into the stroke chain
``⿺⿻[b]#(HSHP)#(N)⿱#(P)土``, because ``廷`` is not one of the 150 components.
Those two spellings are the same glyph but live in different decomposition
conventions, and nothing in the transform set bridges conventions -- so that
comparison measures how deeply we resolved, not whether anything is wrong.  It is
reported as context only.

Usage::

    python -m tools.check_ids_levels --limit 4000
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.target_set import same_glyph

TAIL = re.compile(r"\(([.\*a-z]{0,4})\)$")

# DB-internal agreement must be high; the residual is component *variant*
# characters (魚/𩵋, 糸/糹, 麦/麥) which the structural equivalence deliberately
# does not unify.
MIN_CROSS_LEVEL = 0.95
MAX_FALSE_POSITIVE = 0.01


def load_level(path: str | Path) -> dict[str, list[str]]:
    """``{char: [expression, ...]}`` with suffix annotations stripped."""
    out: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        char = parts[0].strip()
        if not char:
            continue
        exprs = []
        for field in parts[1:]:
            for expr in field.split(";"):
                expr = expr.strip()
                while True:
                    stripped = TAIL.sub("", expr)
                    if stripped == expr:
                        break
                    expr = stripped
                if expr:
                    exprs.append(expr)
        out[char] = exprs
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    lv0 = load_level("ids/ids_lv0.txt")
    lv1 = load_level("ids/ids_lv1.txt")
    lv2 = load_level("ids/ids_lv2.txt")
    print(f"chars: lv0 {len(lv0)}  lv1 {len(lv1)}  lv2 {len(lv2)}")

    for name, d in (("lv0", lv0), ("lv1", lv1), ("lv2", lv2)):
        counts = sorted(len(v) for v in d.values() if v)
        multi = sum(1 for c in counts if c > 1)
        if counts:
            print(
                f"  {name}: expressions/char mean {sum(counts)/len(counts):.2f} "
                f"median {counts[len(counts)//2]} max {counts[-1]}; "
                f"{multi}/{len(counts)} chars list >1 decomposition ({100*multi/len(counts):.1f}%)"
            )

    chars = [c for c in lv0 if lv0[c] and c in lv1 and lv1[c]]
    random.Random(args.seed).shuffle(chars)
    chars = chars[: args.limit]

    def agree(a: dict, b: dict, label: str) -> float:
        ok = bad = 0
        shown = []
        for c in chars:
            if not a[c] or not b.get(c):
                continue
            if same_glyph(a[c][0], b[c][0]):
                ok += 1
            else:
                bad += 1
                if len(shown) < 5:
                    shown.append((c, a[c][0], b[c][0]))
        n = ok + bad
        rate = ok / max(1, n)
        verdict = "PASS" if rate >= MIN_CROSS_LEVEL else "FAIL"
        print(f"\n[{verdict}] {label}: {ok}/{n} agree ({100*rate:.2f}%, need >= {100*MIN_CROSS_LEVEL:.0f}%)")
        for c, x, y in shown:
            print(f"    {c}  {x}   vs   {y}")
        return rate

    rates = [
        agree(lv0, lv1, "same char, lv0 vs lv1"),
        agree(lv1, lv2, "same char, lv1 vs lv2"),
        agree(lv0, lv2, "same char, lv0 vs lv2"),
    ]

    # Negative control: different characters must not be judged equivalent.
    pairs = false_pos = 0
    shown = []
    for i, c in enumerate(chars[:5000]):
        other = chars[(i + 1) % len(chars)]
        if other == c or not lv1[other]:
            continue
        pairs += 1
        if same_glyph(lv1[c][0], lv1[other][0]):
            false_pos += 1
            if len(shown) < 5:
                shown.append((c, lv1[c][0], other, lv1[other][0]))
    fp_rate = false_pos / max(1, pairs)
    verdict = "PASS" if fp_rate <= MAX_FALSE_POSITIVE else "FAIL"
    print(f"\n[{verdict}] different chars falsely judged equivalent: {false_pos}/{pairs} "
          f"({100*fp_rate:.2f}%, need <= {100*MAX_FALSE_POSITIVE:.0f}%)")
    for c, x, o, y in shown:
        print(f"    {c} {x}   ==   {o} {y}")

    # Context only -- see the module docstring: different conventions.
    rows = [
        json.loads(ln)
        for ln in Path("data_codecharts/labels_c150.jsonl").read_text(encoding="utf-8").splitlines()
        if ln
    ]
    random.Random(1).shuffle(rows)
    ok = n = 0
    for e in rows:
        c = e.get("composed")
        if not c or c not in lv1 or not lv1[c]:
            continue
        n += 1
        if same_glyph(e["ids"], lv1[c][0]):
            ok += 1
        if n >= 400:
            break
    print(
        f"\n[context] dataset label vs lv1 for the same char: {ok}/{n} "
        f"({100*ok/max(1,n):.1f}%) -- this measures how deep the c150 resolution went, "
        f"not correctness"
    )

    passed = all(r >= MIN_CROSS_LEVEL for r in rates) and fp_rate <= MAX_FALSE_POSITIVE
    print(f"\n{'ALL CHECKS PASSED' if passed else 'CHECKS FAILED'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
