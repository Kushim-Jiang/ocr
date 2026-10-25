"""Decode K-best IDS candidates once, train against them many times.

The structured loss needs the model's *own* candidates, which means decoding --
and decoding is the one expensive thing in the step.  Measured on a batch of 64,
K=4: decoding every step cost 4.1x a cross-entropy step, and almost all of it is
sequential beam bookkeeping rather than GPU work.

Candidates however change slowly: they are a function of the weights, and the
weights move a little per step.  So decode once, cache, and take many cheap
scoring steps against the cache before refreshing.  This file writes the cache.

Each record stores, per image file, the K best completed parses as *IDS strings*
(not token ids) so the cache stays valid if the vocabulary is rebuilt and stays
readable if something looks wrong.

Usage::

    python -m tools.cache_candidates --checkpoint temp/gen/full64_last.pt \
        --vocab temp/gen/full64_vocab.txt --out temp/gen/cands_extj.jsonl --limit 2000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.target_set import same_glyph


def build_model(ck_path: str, tok: IDSTokenizer, device) -> IDSOCRModel:
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    if ck.get("vocab_size") not in (None, tok.vocab_size):
        raise SystemExit(
            f"vocabulary mismatch: checkpoint {ck.get('vocab_size')} vs vocab file {tok.vocab_size}"
        )
    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        img_size=a.get("image_size", 128),
        embed_dim=a.get("embed_dim", 256),
        enc_depth=a.get("enc_depth", 4),
        dec_depth=a.get("dec_depth", 4),
        num_heads=a.get("num_heads", 8),
        max_seq_len=a.get("max_seq_len", 96),
        dropout=a.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--labels", default="data_codecharts/labels_c150.jsonl")
    ap.add_argument("--image-root", default="data_codecharts/images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cand-k", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=0, help="0 = take it from the checkpoint")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--exclude-extj", action="store_true", default=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = IDSTokenizer.load_vocab(args.vocab)
    ck_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("args", {})
    model = build_model(args.checkpoint, tok, device)
    size = args.image_size or ck_args.get("image_size", 128)
    max_len = ck_args.get("max_seq_len", 96)

    rows = [json.loads(ln) for ln in Path(args.labels).read_text(encoding="utf-8").splitlines() if ln]
    rows = [e for e in rows if e.get("ids") and e.get("file")]
    if args.limit:
        rows = rows[: args.limit]

    tf = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    hit = total = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start : start + args.batch_size]
            images = torch.stack(
                [tf(Image.open(Path(args.image_root) / e["file"]).convert("L")) for e in chunk]
            ).to(device)
            with torch.no_grad():
                memory = model.encoder(images)
                cands = constrained_beam(
                    model,
                    images,
                    tok._id_to_token,
                    tok.bos_id,
                    tok.eos_id,
                    beam=args.cand_k,
                    max_len=max_len,
                    grammar=gram,
                    return_n=args.cand_k,
                    memory=memory,
                )
            for entry, row in zip(cands, chunk):
                texts = [tok.decode(c, strip_special=True) for c in entry]
                texts = [t for t in texts if t]
                gold = row["ids"]
                total += 1
                if any(t == gold or same_glyph(t, gold) for t in texts):
                    hit += 1
                fout.write(
                    json.dumps(
                        {"file": row["file"], "gold": gold, "cands": texts}, ensure_ascii=False
                    )
                    + "\n"
                )
            done = min(start + args.batch_size, len(rows))
            if done % (args.batch_size * 10) < args.batch_size:
                print(
                    f"  {done}/{len(rows)}  top-{args.cand_k} hit {hit/max(1,total):.4f}  "
                    f"({time.time()-t0:.0f}s)",
                    flush=True,
                )

    print(
        f"wrote {total} records to {out_path}; "
        f"correct IDS present in top-{args.cand_k}: {hit/max(1,total):.4f} ({time.time()-t0:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
