"""Is the per-style accuracy gap a *style* effect or a *character* effect?

Ext J is 43% V/B variants but the training corpus is 6.6% V/B, and on Ext J the
model scores 0.59-0.61 on V/B versus 0.81 on G.  Those are different characters
though, so the gap could just be character difficulty.  This measures the same
thing on **seen characters, unseen images** (the trainer's `val` split): if V/B
are also worse there, the model is style-sensitive and rebalancing the training
styles is the lever.

Usage::

    python temp/style_diag.py --checkpoint temp/gen/s2k_best.pt --per-style 60
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint
from model.tokenizer import IDSTokenizer
from tools.eval_all import score_sample
from tools.grammar_decode import IdsGrammar, constrained_beam

EXTJ = (0x323B0, 0x3347F)


def style_of(name: str) -> str:
    m = re.search(r"_([A-Za-z0-9]+)\.png$", name)
    return m.group(1) if m else "NONE"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="temp/gen/s2k_best.pt")
    ap.add_argument("--per-style", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=20)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(Path("temp/gen/s1_vocab.txt"))
    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        **model_kwargs_from_checkpoint(ck),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    size = a.get("image_size", 128)
    max_len = a.get("max_seq_len", 96)
    root = Path("data_hi")
    rows = [
        json.loads(line)
        for line in (root / "labels_c150.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    rows = [r for r in rows if not (r["ids"] and EXTJ[0] <= ord(r["ids"][0]) <= EXTJ[1])]
    random.Random(11).shuffle(rows)
    val = rows[int(len(rows) * 0.97) :]

    by_style: dict[str, list[dict]] = defaultdict(list)
    for r in val:
        by_style[style_of(r["file"])].append(r)

    tf = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)

    print(f"{'style':6s} {'n':>5s} {'gly_raw':>8s} {'either':>8s}  "
          f"{'train share':>11s} {'extj share':>10s}")
    shares = {"G": 0.261, "T": 0.222, "J": 0.196, "P": 0.090, "K": 0.080,
              "H": 0.066, "V": 0.053, "S": 0.014, "B": 0.013, "U": 0.004}
    extj = {"G": 0.228, "V": 0.225, "T": 0.213, "B": 0.205, "S": 0.059,
            "K": 0.040, "U": 0.029}
    with torch.no_grad():
        for st in sorted(by_style, key=lambda k: -len(by_style[k])):
            chunk = by_style[st][: args.per_style]
            hits = {"gly_raw": 0, "either": 0}
            for start in range(0, len(chunk), args.batch_size):
                part = chunk[start : start + args.batch_size]
                imgs = torch.stack(
                    [tf(Image.open(root / "images" / r["file"]).convert("L")) for r in part]
                ).to(device)
                seqs = constrained_beam(
                    model, imgs, tok._id_to_token, tok.bos_id, tok.eos_id, beam=1,
                    max_len=max_len, grammar=gram, return_n=1,
                )
                for cand, row in zip(seqs, part):
                    if cand and isinstance(cand[0], list):
                        cand = cand[0]
                    pred = tok.decode(cand, strip_special=True)
                    sc = score_sample(pred, row["ids"], tok, max_len)
                    hits["gly_raw"] += sc["gly_raw"]
                    hits["either"] += sc["either"]
            n = len(chunk)
            print(f"{st:6s} {n:5d} {hits['gly_raw'] / n:8.3f} {hits['either'] / n:8.3f}  "
                  f"{shares.get(st, 0):11.3f} {extj.get(st, 0):10.3f}")


if __name__ == "__main__":
    main()
