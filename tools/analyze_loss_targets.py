"""Does the equivalence-class loss actually have anything to work with?

Before training we need to know whether the set-valued objective is meaningful on
this data, or whether it collapses to single-target cross entropy.  Three
measurements decide it:

1. after restricting candidates to strings the model can actually *write*
   (every symbol in the vocabulary), how large is the class?
2. of the multis, how many differ by structure rather than only by a suffix?
3. do multiple style images of the same character carry *different* canon labels,
   and are those differences inside the class?  This is the only way
   single-target CE receives contradictory supervision, so it is the only thing
   the marginal loss can genuinely fix.

Usage::

    python -m tools.analyze_loss_targets --samples 400
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer
from tools.target_set import same_glyph, target_set
from tools.train_gen import _expressible


def tree_shape(ids: str) -> str:
    """Structure only: operators and arity, no operands."""
    from idsparser.parser import IDSComposite, IDSLeaf, parse_node

    def walk(n):
        if isinstance(n, IDSComposite):
            return "(" + n.operator + "".join(walk(c) for c in n.children) + ")"
        if isinstance(n, IDSLeaf):
            return "L"
        return "P"

    try:
        return walk(parse_node(ids))
    except Exception:  # noqa: BLE001
        return "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data_codecharts/labels_c150.jsonl")
    ap.add_argument("--vocab", default="temp/gen/full64_vocab.txt")
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--cap", type=int, default=8)
    ap.add_argument("--raw-cap", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tok = IDSTokenizer.load_vocab(args.vocab)
    unk = tok._token_to_id.get("<UNK>", -1)
    rows = [json.loads(ln) for ln in Path(args.labels).read_text(encoding="utf-8").splitlines() if ln]
    rows = [e for e in rows if e.get("ids") and e.get("composed")]
    random.Random(args.seed).shuffle(rows)

    # ── 1+2. writable class size, and how much of it is structural ──────
    labels = list({e["ids"] for e in rows[: args.samples * 4]})[: args.samples]
    sizes, shapes, unk_dropped = [], [], 0
    for lab in labels:
        raw = list(target_set(lab, args.raw_cap))
        ok = [v for v in raw if _expressible(tok, v, unk)]
        unk_dropped += len(raw) - len(ok)
        keep = ([lab] + [v for v in ok if v != lab])[: args.cap]
        sizes.append(len(keep))
        shapes.append(len({tree_shape(v) for v in keep}))
    n = len(labels)
    dist = collections.Counter(sizes)
    print(f"writable class size over {n} labels (cap {args.cap}):")
    for k in sorted(dist):
        print(f"    |T|={k}: {dist[k]:4d}  ({100*dist[k]/n:5.1f}%)")
    print(f"  mean {sum(sizes)/n:.2f}   >1 member: {100*sum(1 for s in sizes if s > 1)/n:.1f}%")
    print(f"  mean distinct *structures* {sum(shapes)/n:.2f}")
    print(f"  candidates dropped as unwritable: {unk_dropped} of {n*args.raw_cap} "
          f"({100*unk_dropped/(n*args.raw_cap):.1f}%)")

    # ── 3. cross-style label conflicts ──────────────────────────────────
    by_char: dict[str, list[str]] = collections.defaultdict(list)
    for e in rows:
        by_char[e["composed"]].append(e["ids"])
    multi = {c: ls for c, ls in by_char.items() if len(set(ls)) > 1}
    total_chars = len(by_char)
    conflict_equiv = conflict_real = 0
    examples = []
    for c, ls in list(multi.items())[:2000]:
        u = sorted(set(ls))
        for a in range(len(u)):
            for b in range(a + 1, len(u)):
                if same_glyph(u[a], u[b]):
                    conflict_equiv += 1
                else:
                    conflict_real += 1
                    if len(examples) < 5:
                        examples.append((c, u[a], u[b]))
    print(f"\ncross-style labels: {len(multi)}/{total_chars} characters carry >1 distinct label "
          f"({100*len(multi)/max(1,total_chars):.1f}%)")
    print(f"  of those pairs, equivalent under the metric : {conflict_equiv}")
    print(f"  genuinely different (real contradiction)    : {conflict_real}")
    for c, a, b in examples:
        print(f"    {c}  {a}\n       vs {b}")


if __name__ == "__main__":
    main()
