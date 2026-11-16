"""Multi-view decoding: does agreement across scales pick a better candidate?

The decoder already returns four *different* writings per image (HISTORY 5.19.3) and
every selector tried so far fails to beat rank-1 (`cluster` 0.6950, `longest`
0.2717, `shortest` 0.3983 against 0.6983).  A selector needs a signal that is not
already in the candidate scores; the one signal never tried here is *another view
of the same image*.  A writing that survives at two scales is more likely to be
read from the image than one that only exists because of an upsampling artefact.

Two things are measured, and they answer different questions:

``view1``       rank-1 of the first view (the current production path)
``union``       any candidate in any view -- the ceiling of *any* selector over the
                views, so it says whether the candidate pool is worth selecting from
``agree``       the selector: sum over views of ``1/rank`` for the same string, ties
                broken by view-1 rank.  This is a real (cheap) method, not an oracle

Cost: one encoder pass and one beam per view, so ``views=2`` is ~2x the decode time.
It is reported separately from the single-view number for exactly that reason.

Usage
-----
    python -m tools.tta_eval --ckpt temp/gen/font1_best.pt --n 600 --scales 1.0 1.15
    python -m tools.tta_eval --ckpt temp/gen/x.pt --n 0 --scales 1.0 1.2 --beam 4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint
from model.tokenizer import IDSTokenizer
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.structure import Normalizer
from tools.eval_vs import vocab_for, pool_memory, ROOTS


@torch.no_grad()
def decode_view(model, tok, gram, rows, root, size, scale, max_len, beam, batch, device, mem_pool,
                patch=4):
    side = max(patch, int(round(size * scale / patch))) * patch
    out = []
    for s in range(0, len(rows), batch):
        chunk = rows[s : s + batch]
        xb = torch.stack(
            [
                torch.from_numpy(
                    np.asarray(Image.open(root / "images" / r["file"]).convert("L").resize(
                        (side, side), Image.BILINEAR), dtype=np.float32) / 127.5 - 1.0
                )[None]
                for r in chunk
            ]
        ).to(device)
        seqs = constrained_beam(
            model, xb, tok._id_to_token, tok.bos_id, tok.eos_id, beam=beam, max_len=max_len,
            grammar=gram, return_n=beam, memory=pool_memory(model.encoder(xb), mem_pool),
        )
        for e in seqs:
            if e and isinstance(e[0], int):
                e = [e]
            out.append([tok.decode(c, strip_special=True) for c in (e or [])])
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--source", choices=["hi", "lo"], default="lo")
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 1.15])
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(vocab_for(ckpt))
    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        **model_kwargs_from_checkpoint(ck),
    ).to(device).eval()
    model.load_state_dict(ck["model_state_dict"])

    size = a.get("image_size", 128)
    patch = a.get("patch_size", 4)
    max_len = a.get("max_seq_len", 96)
    mem_pool = int(a.get("mem_pool", 1) or 1)
    root = ROOTS[args.source]
    rows = [json.loads(l) for l in (root / "labels_extj.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if args.n:
        rows = rows[: args.n]
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    norm = Normalizer.with_labels(root / "labels_extj.jsonl")

    views = [
        decode_view(model, tok, gram, rows, root, size, sc, max_len, args.beam, args.batch,
                    device, mem_pool, patch)
        for sc in args.scales
    ]

    n = len(rows)
    hit_char = hit_ids = hit_any_char = hit_any_ids = hit_agree_char = hit_agree_ids = 0
    pick_changed = 0
    dump = []
    for i, r in enumerate(rows):
        score: dict[str, float] = defaultdict(float)
        for v in views:
            for rank, text in enumerate(v[i]):
                if text:
                    score[text] += 1.0 / (rank + 1)
        agree = max(score, key=lambda t: (score[t], views[0][i].index(t) if t in views[0][i] else 99))
        base = views[0][i][0] if views[0][i] else ""
        pick_changed += agree != base
        hit_char += bool(norm.same(base, r["composed"]))
        hit_ids += bool(norm.same(base, r["ids"]))
        hit_agree_char += bool(norm.same(agree, r["composed"]))
        hit_agree_ids += bool(norm.same(agree, r["ids"]))
        hit_any_char += any(norm.same(t, r["composed"]) for v in views for t in v[i] if t)
        hit_any_ids += any(norm.same(t, r["ids"]) for v in views for t in v[i] if t)
        dump.append({"file": r["file"], "base": base, "agree": agree,
                     "cands": [t for v in views for t in v[i]]})

    print(f"{ckpt.stem}  scales={args.scales}  src={args.source}  beam={args.beam}  n={n}")
    print(f"  view1   vs_char={hit_char / n:.4f}  vs_ids={hit_ids / n:.4f}")
    print(f"  agree   vs_char={hit_agree_char / n:.4f}  vs_ids={hit_agree_ids / n:.4f}"
          f"   (changed {pick_changed / n:.1%} of picks)")
    print(f"  union   vs_char={hit_any_char / n:.4f}  vs_ids={hit_any_ids / n:.4f}   (selector ceiling)")
    if args.out:
        Path(args.out).write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
