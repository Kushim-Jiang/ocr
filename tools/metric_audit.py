"""Which of the two reference conventions is the accuracy, and how big is the gap?

``tools/eval_all.py`` reports ``gly_raw`` and ``gly_rt`` for the same
predictions, and on ``s2k`` they differ by 19 points (0.6518 vs 0.8440).  That is
too large to be a curiosity: it decides whether the project is at 65% or 84%.
This tool decomposes the gap instead of choosing a side.

Every prediction/gold pair is placed in a 2x2 table of two independent tests:

``same_glyph``   the two strings describe the same glyph, allowing re-bracketing
                 and re-granularity (``tools/target_set.py``)
``token_equal``  the prediction is exactly the token sequence of the gold label

The four cells mean different things:

``both``         correct however you measure it
``glyph only``   a different-but-equivalent spelling was accepted -- this is why
                 ``same_glyph`` exists, and why raw string equality undersells
``token only``   **the model emitted precisely the label's token sequence and
                 still ranks as wrong.**  The tokenizer rewrites primitive
                 parameters (``#(-丿𠃌)`` becomes ``[-#(P)#(HSg)]``), so for these
                 labels the stored string is unreachable: no model can satisfy
                 both tests at once.  The count of this cell is a hard cap on any
                 string-based metric, and it is not the model's fault
``neither``      wrong under both tests
``--injective`` decides whether the ``token only`` cell may be counted as
correct: if every holdout label has a distinct token sequence, accepting a token
match can never accept another character's description.

Usage::

    python -m tools.metric_audit --dump temp/gen/tax_s2k_best.jsonl
    python -m tools.metric_audit --dump ... --injective
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer
from tools.target_set import same_glyph, token_equal


def load_dump(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_vocab(path: Path) -> IDSTokenizer:
    return IDSTokenizer.load_vocab(path)


def audit(rows: list[dict], tok: IDSTokenizer, examples: int) -> dict:
    cell = Counter()
    wrong_both: list[tuple[str, str]] = []
    token_only: list[tuple[str, str]] = []
    glyph_only: list[tuple[str, str]] = []
    for r in rows:
        pred, gold = r["pred"], r["gold"]
        g = pred == gold or same_glyph(pred, gold)
        t = token_equal(tok, pred, gold)
        cell[(g, t)] += 1
        if not g and not t and len(wrong_both) < examples:
            wrong_both.append((pred, gold))
        elif t and not g and len(token_only) < examples:
            token_only.append((pred, gold))
        elif g and not t and len(glyph_only) < examples:
            glyph_only.append((pred, gold))
    return {
        "cell": cell,
        "n": len(rows),
        "wrong_both": wrong_both,
        "token_only": token_only,
        "glyph_only": glyph_only,
    }


def injectivity(labels: list[str], tok: IDSTokenizer) -> dict:
    """Can a token match be mistaken for another character's description?

    ``rt`` collisions between *different* labels are the failure mode that would
    make accepting a token match unsound; the same collision inside one label is
    harmless (two spellings that the tokenizer cannot distinguish anyway).
    """
    seqs: dict[tuple[int, ...], set[str]] = {}
    for label in labels:
        seq = tuple(tok.encode(label, max_len=96))
        if tok.eos_id in seq:
            seq = seq[: seq.index(tok.eos_id) + 1]
        seqs.setdefault(seq, set()).add(label)
    colliding = {k: v for k, v in seqs.items() if len(v) > 1}
    return {
        "labels": len(labels),
        "distinct_token_seqs": len(seqs),
        "colliding_groups": len(colliding),
        "colliding_labels": sum(len(v) for v in colliding.values()),
        "examples": list(colliding.values())[:5],
    }


def trainer_slice(n: int, seed: int, total: int) -> set[int]:
    """Row indices ``tools.train_gen`` evaluates, to compare against its log.

    The trainer does ``random.Random(seed).shuffle(hold_rows)`` and then takes
    the first ``eval_samples`` rows, so its "EXT J" column is a fixed random
    subset, not the full holdout.  Reproducing that subset lets a full-set dump
    be re-scored on exactly the rows a training log reports, which is what makes
    two runs' curves comparable.
    """
    order = list(range(total))
    random.Random(seed).shuffle(order)
    return set(order[:n])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="temp/gen/tax_s2k_best.jsonl")
    ap.add_argument("--vocab", default="temp/gen/s1_vocab.txt")
    ap.add_argument("--labels", default="data_hi/labels_extj.jsonl")
    ap.add_argument("--examples", type=int, default=4)
    ap.add_argument("--injective", action="store_true")
    ap.add_argument("--trainer-slice", type=int, default=0,
                    help="restrict to the rows the trainer evaluates (0 = off)")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tok = load_vocab(Path(args.vocab))
    rows = load_dump(Path(args.dump))
    if args.trainer_slice:
        keep = trainer_slice(args.trainer_slice, args.seed, len(rows))
        rows = [r for r in rows if r["idx"] in keep]
        print(f"restricted to the trainer's eval slice: {len(rows)} rows (seed {args.seed})")
    res = audit(rows, tok, args.examples)
    cell, n = res["cell"], res["n"]

    strict = cell[(True, True)] / n
    print(f"n = {n}")
    print(f"{'':14s} {'token equal':>12s} {'token differs':>14s}")
    print(f"{'same_glyph':14s} {cell[(True, True)]:12d} {cell[(True, False)]:14d}")
    print(f"{'not same_glyph':14s} {cell[(False, True)]:12d} {cell[(False, False)]:14d}")

    print(f"\nstring equal                  {strict:.4f}")
    print(f"same_glyph (raw reference)    {(cell[(True, True)] + cell[(True, False)]) / n:.4f}")
    print(f"token equal (representable)   {(cell[(True, True)] + cell[(False, True)]) / n:.4f}")
    print(f"either (sound metric)         "
          f"{(cell[(True, True)] + cell[(True, False)] + cell[(False, True)]) / n:.4f}")
    print(f"\nunreachable by construction   {cell[(False, True)] / n:.4f}  "
          f"(label's token sequence has no equivalent string)")
    print(f"equivalent spelling accepted  {cell[(True, False)] / n:.4f}")
    print(f"genuinely wrong               {cell[(False, False)] / n:.4f}  "
          f"<- the only thing worth optimising")

    for name, pairs in (
        ("token equal but rejected by same_glyph", res["token_only"]),
        ("same_glyph but different tokens", res["glyph_only"]),
        ("wrong under both", res["wrong_both"]),
    ):
        if not pairs:
            continue
        print(f"\n{name}:")
        for pred, gold in pairs:
            print(f"  gold {gold}\n  pred {pred}")

    if args.injective:
        labels = [
            json.loads(line)["ids"]
            for line in Path(args.labels).read_text(encoding="utf-8").splitlines()
            if line
        ]
        rep = injectivity(labels, tok)
        print(f"\ninjectivity over {rep['labels']} holdout labels: "
              f"{rep['distinct_token_seqs']} distinct token sequences, "
              f"{rep['colliding_groups']} colliding groups "
              f"({rep['colliding_labels']} labels)")
        for group in rep["examples"]:
            print(f"  collision: {sorted(group)}")


if __name__ == "__main__":
    main()
