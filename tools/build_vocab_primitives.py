"""Extend the vocabulary with the chain primitives the labels actually use.

`IDSTokenizer.tokenize` cannot round-trip a ``#(…)`` chain primitive unless the whole
string is a token: it decomposes it into brackets and `decode` never rebuilds it.
23.1% of the training labels and 23.7% of the holdout hold such a primitive, so they
are unreachable -- no decoding can produce a string equal to the reference, and the
`fit 0.765` ceiling of HISTORY 5.10.1 is exactly this.

The primitives are frequent and few, they are learned from the **training** labels
only, and every primitive the holdout uses already occurs there (145 training
primitives cover all 47 holdout ones), so this adds no test information.

    python -m tools.build_vocab_primitives --out temp/gen/s1_vocab_prim.txt
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="temp/gen/s1_vocab.txt")
    ap.add_argument("--train-labels", default="data_hi/labels_c150.jsonl")
    ap.add_argument("--out", default="temp/gen/s1_vocab_prim.txt")
    args = ap.parse_args()

    base = IDSTokenizer.load_vocab(Path(args.vocab))
    tokens = [base._id_to_token[i] for i in range(base.vocab_size)]
    known = set(tokens)

    prim = collections.Counter()
    for line in Path(args.train_labels).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        s = json.loads(line)["ids"]
        i = 0
        while True:
            j = s.find("#(", i)
            if j < 0:
                break
            k = s.find(")", j)
            if k < 0:
                break
            prim[s[j : k + 1]] += 1
            i = k + 1

    missing = sorted((p for p in prim if p not in known), key=lambda p: (-prim[p], p))
    out = tokens + missing
    Path(args.out).write_text("\n".join(out), encoding="utf-8")
    print(f"{len(tokens)} base tokens + {len(missing)} chain primitives -> {args.out} "
          f"({len(out)} total)")
    print("most frequent additions:")
    for p in missing[:8]:
        print(f"   {p}  x{prim[p]}")

    tok = IDSTokenizer.load_vocab(Path(args.out))
    sample = [json.loads(l)["ids"] for l in
              Path(args.train_labels).read_text(encoding="utf-8").splitlines()[:2000] if l]
    ok = sum(1 for s in sample if tok.decode(tok.encode(s, max_len=96), strip_special=True) == s)
    print(f"round-trip on 2,000 training labels: {ok}/{len(sample)} ({ok / len(sample):.1%})")


if __name__ == "__main__":
    main()
