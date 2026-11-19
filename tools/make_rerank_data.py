"""Decode training rows to collect the alternatives a verifier has to arbitrate.

A verifier trained against random labels is useless -- the smoke test already picks
the right label out of four with 0.99 because the alternatives are unrelated.  The
real choice is between the generator's own beam candidates, which differ by a leaf or
by a bracketing, so this dumps exactly those for a sample of training rows.

    python -m tools.make_rerank_data --ckpt temp/gen/vitprim2_best.pt --rows 40000 \
        --out temp/gen/rerank_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import (  # noqa: E402
    IDSOCRModel,
    load_generator_state,
    model_kwargs_from_checkpoint,
)
from model.tokenizer import IDSTokenizer  # noqa: E402
from tools.eval_vs import predict, vocab_for  # noqa: E402
from tools.grammar_decode import IdsGrammar  # noqa: E402
from tools.structure import Normalizer  # noqa: E402
from tools.train_gen import is_extj  # noqa: E402

ROOT = Path("data_hi")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rows", type=int, default=40000)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="temp/gen/rerank_train.jsonl")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(vocab_for(ckpt))
    model = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                        pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    load_generator_state(model, ck["model_state_dict"])
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    norm = Normalizer.with_labels(ROOT / "labels_extj.jsonl")
    size = a.get("image_size", 128)
    max_len = a.get("max_seq_len", 96)

    rows = []
    for line in (ROOT / "labels_c150.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        if not is_extj(r.get("file", "")):
            rows.append(r)
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.rows]
    print(f"{len(rows)} training rows to decode", flush=True)

    out = []
    t0 = time.time()
    for s in range(0, len(rows), 512):
        chunk = rows[s : s + 512]
        images = [Image.open(ROOT / "images" / r["file"]) for r in chunk]
        preds = predict(model, tok, gram, images, size, max_len, args.beam, args.batch, device,
                        int(a.get("mem_pool", 1) or 1))
        for r, cands in zip(chunk, preds):
            gold = r["ids"]
            # Keep only genuinely different spellings: an equivalent-but-different
            # string is not a negative, it is a second correct answer.
            alts = [c for c in cands if c and not norm.same(c, gold)]
            if not alts:
                continue
            out.append({"file": str(ROOT / "images" / r["file"]), "gold": gold,
                        "gold_text": r.get("composed", ""), "cands": alts})
        if (s // 512) % 10 == 0:
            print(f"  {s + len(chunk)}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)

    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} rows with hard negatives -> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
