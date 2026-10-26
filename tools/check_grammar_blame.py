"""Which tokens does the grammar wrongly forbid?

Unconstrained incremental decoding reproduces the gold sequence exactly on the
validation split (1.0000), while grammar-constrained decoding manages 0.7650 on
the same images.  So the automaton is rejecting tokens that belong in a valid
label.  This walks the gold sequences through the automaton and reports the first
token it refuses, which identifies the misclassified token class.
"""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import parse_node
from model.tokenizer import IDSTokenizer
from tools.grammar_decode import IDC_ARITY, IdsGrammar
from tools.target_set import canonical_form


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tok = IDSTokenizer.load_vocab("temp/gen/night1_vocab.txt")
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)

    rows = [json.loads(ln) for ln in open("data_codecharts/labels_c150.jsonl", encoding="utf-8") if ln]
    rows = [e for e in rows if e.get("ids") and e.get("composed")]
    random.Random(11).shuffle(rows)
    sample = [dict(e, ids=canonical_form(e["ids"])) for e in rows[:400]]

    blame = collections.Counter()
    examples: dict[str, list[str]] = {}
    rejected = 0
    for e in sample:
        ids = tok.encode(e["ids"], max_len=96)
        stack, depth = gram.start(), 0
        ok = True
        for pos, t in enumerate(ids[1:], start=1):
            if t == tok.pad_id:
                break
            if t == tok.eos_id:
                if not gram.complete(stack, depth):
                    blame["<EOS> before completion"] += 1
                    rejected += 1
                    ok = False
                break
            r = gram.advance(stack, depth, t)
            if r is None:
                name = tok._id_to_token[t]
                blame[name] += 1
                rejected += 1
                examples.setdefault(name, []).append(e["ids"])
                ok = False
                break
            stack, depth = r
        if ok and not gram.complete(stack, depth):
            blame["incomplete at end"] += 1
            rejected += 1

    print(f"gold labels rejected by the automaton: {rejected}/{len(sample)}\n")
    for name, n in blame.most_common(25):
        flags = []
        flags.append("idc" if name in IDC_ARITY else "")
        flags.append("param" if name.startswith("[") else "")
        try:
            node = parse_node(name)
            flags.append(f"parses-as-{type(node).__name__}")
        except Exception as exc:  # noqa: BLE001
            flags.append(f"unparseable({type(exc).__name__})")
        print(f"  {n:4d}  {name!r:28s} {' '.join(f for f in flags if f)}")
        if name in examples:
            print(f"        e.g. {examples[name][0]}")

    # How many vocabulary tokens does the automaton consider emittable at all?
    node_mask = gram.mask_table("cpu")[2]
    leaves = [tok._id_to_token[i] for i in node_mask.nonzero().flatten().tolist()]
    print(f"\ntokens the automaton will ever allow as a node: {len(leaves)}/{gram.vocab}")
    blocked = [
        tok._id_to_token[i]
        for i in range(gram.vocab)
        if not bool(node_mask[i]) and not bool(gram.is_special[i])
    ]
    print(f"never allowed ({len(blocked)}): {blocked}")


if __name__ == "__main__":
    main()
