"""Build a tokenizer vocabulary file from a label file.

Usage::

    python -m tools.build_vocab --labels data_codecharts/labels.jsonl \
        --out data_codecharts/vocab.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.dataset import load_label_entries
from model.tokenizer import IDSTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels.jsonl")
    ap.add_argument("--out", default=None, help="Output vocab path (default <data-root>/vocab.txt)")
    args = ap.parse_args()

    samples = load_label_entries(args.data_root, args.labels)
    tokenizer = IDSTokenizer.from_labels(e["ids"] for e in samples)

    out = Path(args.out) if args.out else Path(args.data_root) / "vocab.txt"
    tokenizer.save_vocab(out)
    print(
        f"{len(samples)} samples -> {tokenizer.vocab_size} tokens "
        f"({len(tokenizer._primitives)} primitives, {len(tokenizer._components)} components) -> {out}"
    )


if __name__ == "__main__":
    main()
