"""Which token bigrams does the model produce that the training dialect never has?

The operator-before-bracket rule (`tools/dialect_audit.py`) was worth +1.2 `vs_char`
for free, because the reference dialect contains no such bigram.  This script asks the
same question for *every* token bigram: build the set of bigrams that occur in the
training labels, then report

  * how many holdout gold labels contain a bigram outside that set -- if this is ~0 the
    constraint is safe to apply to the holdout, because it cannot remove a correct
    answer;
  * which forbidden bigrams the model actually emits, ranked by frequency -- the
    candidates for the next mask.

    python -m tools.bigram_audit --dump temp/gen/vitcc2.full.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer  # noqa: E402


def bigrams(tok, text: str, max_len: int) -> list[tuple[str, str]]:
    ids = [t for t in tok.encode(text, max_len=max_len) if t not in (tok.bos_id, tok.eos_id, tok.pad_id)]
    toks = [tok._id_to_token[t] for t in ids]
    return list(zip(toks, toks[1:]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-labels", default="data_hi/labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="data_codecharts/labels_extj.jsonl")
    ap.add_argument("--dump", nargs="+", default=["temp/gen/vitcc2.full.json"])
    ap.add_argument("--vocab", default="temp/gen/s1_vocab.txt")
    args = ap.parse_args()

    tok = IDSTokenizer.load_vocab(Path(args.vocab))
    train: set[tuple[str, str]] = set()
    for line in Path(args.train_labels).read_text(encoding="utf-8").splitlines():
        if line:
            train.update(bigrams(tok, json.loads(line)["ids"], 96))
    print(f"training dialect: {len(train)} distinct bigrams", flush=True)

    hold = collections.Counter()
    rows_bad = 0
    total = 0
    for line in Path(args.holdout_labels).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        total += 1
        bad = [b for b in bigrams(tok, json.loads(line)["ids"], 96) if b not in train]
        rows_bad += bool(bad)
        hold.update(bad)
    print(f"holdout gold: {rows_bad}/{total} rows ({rows_bad / total:.2%}) contain an unseen bigram")
    for b, n in hold.most_common(5):
        print(f"   gold unseen: {b} x{n}")

    for spec in args.dump:
        data = json.loads(Path(spec).read_text(encoding="utf-8"))
        pred = collections.Counter()
        rows = 0
        for r in data:
            bad = [b for b in bigrams(tok, r.get("pred", ""), 96) if b not in train]
            rows += bool(bad)
            pred.update(bad)
        print(f"{Path(spec).stem}: {rows}/{len(data)} rows ({rows / len(data):.1%}) predict an unseen bigram")
        for (a, b), n in pred.most_common(12):
            print(f"   pred unseen: {a!r} -> {b!r}  x{n}")


if __name__ == "__main__":
    main()
