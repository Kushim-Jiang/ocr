"""Can a finite component alphabet describe every character, including unseen ones?

This is the property the whole project depends on: a new character must be
*writable* without retraining, which means its decomposition must terminate in a
closed alphabet of structural operators, primitives and a small set of basic
characters.  If it does, the output vocabulary is finite while the input space is
not -- that is the entire case for generating IDS instead of classifying.

The check has to go through ``db.resolve()``, the same call the label generator
uses (``tools/generate_codecharts.py``).  A raw level-0 string still has ordinary
characters as leaves (``丄`` -> ``⿱丨一``), and only ``resolve`` recurses until every
branch is a stroke primitive; checking raw strings instead reports 96% of the
database as unrepresentable, which is an artefact of the wrong entry point.

Reported:

* what the vocabulary contains, split into *closed* tokens (operators, primitives,
  chain parameters -- finite by definition) and *character leaves* (usable only if
  that character is one of the alphabet);
* how many database entries, each resolved to primitives, need a token that does
  not exist.  A non-zero count is not a model problem: it means some characters
  are unrepresentable no matter how well the model learns.

Usage::

    python -m tools.vocab_coverage
    python -m tools.vocab_coverage --first 20000 --show 10
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import load_ids
from model.tokenizer import IDSTokenizer

IDC = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿")


def classify_vocab(tok: IDSTokenizer) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = collections.defaultdict(list)
    for tid in sorted(tok._id_to_token):
        t = tok._id_to_token[tid]
        if t in ("<BOS>", "<EOS>", "<PAD>", "<UNK>"):
            buckets["special"].append(t)
        elif t and t[0] in IDC:
            buckets["operator"].append(t)
        elif t.startswith("#("):
            buckets["primitive"].append(t)
        elif t.startswith("[") or t in ("[", "]", "-", ".", ",", ":"):
            buckets["chain_param"].append(t)
        else:
            buckets["character_leaf"].append(t)
    return buckets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="temp/gen/s1_vocab.txt")
    ap.add_argument("--db", default="ids/ids_lv0.txt")
    ap.add_argument("--first", type=int, default=0, help="check only the first N entries")
    ap.add_argument("--show", type=int, default=10, help="unrepresentable examples to print")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tok = IDSTokenizer.load_vocab(Path(args.vocab))
    buckets = classify_vocab(tok)

    print(f"vocabulary {tok.vocab_size} tokens")
    for name in ("operator", "primitive", "chain_param", "character_leaf", "special"):
        items = buckets.get(name, [])
        sample = " ".join(items[:14]) if name != "special" else " ".join(items)
        print(f"  {name:15s} {len(items):4d}   {sample}")
    print(f"\n  -> closed tokens: {len(buckets.get('operator', []))} operators + "
          f"{len(buckets.get('primitive', []))} primitives + "
          f"{len(buckets.get('chain_param', []))} chain params; "
          f"plus {len(buckets.get('character_leaf', []))} character leaves")

    db = load_ids(args.db)
    keys = list(db.keys()) if hasattr(db, "keys") else list(db._data)
    if args.first:
        keys = keys[: args.first]
    unk = tok._token_to_id.get("<UNK>", -1)
    need: collections.Counter = collections.Counter()
    total = n_bad = n_empty = 0
    bad: list[tuple[str, str, str]] = []
    for key in keys:
        try:
            trees = db.resolve(key)
        except Exception:  # noqa: BLE001
            continue
        if not trees:
            n_empty += 1
            continue
        total += 1
        try:
            s = str(trees[0])
        except Exception:  # noqa: BLE001
            continue
        missing = [p for p in tok.tokenize(s) if tok._token_to_id.get(p, unk) == unk]
        for piece in missing:
            need[piece] += 1
        if missing:
            n_bad += 1
            if len(bad) < args.show:
                bad.append((key, s, "".join(missing)))

    print(f"\ndatabase entries resolved {total}  (no decomposition: {n_empty})")
    print(f"entries needing a token outside the vocabulary: {n_bad} / {total} "
          f"= {n_bad / max(1, total):.5f}")
    if need:
        print("missing tokens (count):")
        for t, c in need.most_common(20):
            print(f"  {t!r}  {c}")
    for key, s, miss in bad:
        print(f"  e.g. {key!r} -> {s[:60]!r}  missing {miss!r}")


if __name__ == "__main__":
    main()
