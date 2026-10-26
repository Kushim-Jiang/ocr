"""Is grammar-constrained decoding excluding reachable labels?

Grammar-constrained decoding is only sound if every gold label is reachable: a
label whose tokens the automaton rejects can never be produced, no matter how
good the model is.  This script measures that directly:

  * how many validation labels the automaton cannot emit at all;
  * unconstrained greedy vs grammar-constrained greedy on the same images.

Earlier runs of this script reported every label as unreachable, which was a bug
in the helper (it fed ``<EOS>`` to ``advance``), not a grammar defect.  See
HISTORY.md 5.13 for the two real defects found this way: stroke-chain brackets
must claim a parent slot, and ``⿾``/``⿿`` are unary operators.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.target_set import canonical_form


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tok = IDSTokenizer.load_vocab("temp/gen/night1_vocab.txt")
    ck = torch.load("temp/gen/night1_best.pt", map_location="cuda", weights_only=False)
    a = ck["args"]
    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        img_size=a["image_size"],
        embed_dim=a["embed_dim"],
        enc_depth=a["enc_depth"],
        dec_depth=a["dec_depth"],
        num_heads=a["num_heads"],
        max_seq_len=a["max_seq_len"],
        enc_stages=a.get("enc_stages"),
    ).cuda()
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    rows = [json.loads(ln) for ln in open("data_codecharts/labels_c150.jsonl", encoding="utf-8") if ln]
    rows = [e for e in rows if e.get("ids") and e.get("composed")]
    random.Random(a["seed"]).shuffle(rows)
    va = rows[int(len(rows) * 0.97) :][:200]
    va = [dict(e, ids=canonical_form(e["ids"])) for e in va]

    gram = IdsGrammar(tok._id_to_token, tok.eos_id)

    def reachable(ids_str: str) -> bool:
        """True when the automaton can emit every token *and* ends complete.

        Feeding ``encode()``'s ids directly was wrong twice over: it includes the
        terminating ``<EOS>``, which ``advance`` must reject, so every label came
        back "unreachable" and the count was meaningless.  Walk the label's
        ``tokenize()`` output instead and finish with a completeness check.
        """
        stack, depth = gram.start(), 0
        for t in tok.tokenize(ids_str):
            tid = tok._token_to_id.get(t)
            if tid is None:
                return False
            r = gram.advance(stack, depth, tid)
            if r is None:
                return False
            stack, depth = r
        return gram.complete(stack, depth)

    bad = [e["ids"] for e in va if not reachable(e["ids"])]
    print(f"val labels the automaton cannot emit: {len(bad)}/{len(va)}")
    for b in bad[:8]:
        print("   ", b)

    tf = transforms.Compose(
        [
            transforms.Resize((a["image_size"], a["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    im = torch.stack(
        [tf(Image.open("data_codecharts/images/" + e["file"]).convert("L")) for e in va]
    ).cuda()

    with torch.no_grad():
        gd = model.generate(im, max_len=a["max_seq_len"])
    greedy = [tok.decode(s.tolist(), strip_special=True) for s in gd]
    with torch.no_grad():
        cb = constrained_beam(
            model, im, tok._id_to_token, tok.bos_id, tok.eos_id,
            beam=1, max_len=a["max_seq_len"], grammar=gram,
        )
    cbeam = [tok.decode(s, strip_special=True) for s in cb]

    ok_g = sum(1 for e, p in zip(va, greedy) if canonical_form(p) == canonical_form(e["ids"]))
    ok_c = sum(1 for e, p in zip(va, cbeam) if canonical_form(p) == canonical_form(e["ids"]))
    print()
    print(f"unconstrained greedy : {ok_g/len(va):.4f}")
    print(f"grammar-constrained  : {ok_c/len(va):.4f}")

    only_greedy = [(e["ids"], p) for e, p, q in zip(va, greedy, cbeam)
                   if canonical_form(p) == canonical_form(e["ids"]) and canonical_form(q) != canonical_form(e["ids"])]
    print(f"right without the grammar, wrong with it: {len(only_greedy)}")
    for gold, pred in only_greedy[:5]:
        print("   gold  ", gold)
        print("   greedy", pred)


if __name__ == "__main__":
    main()
