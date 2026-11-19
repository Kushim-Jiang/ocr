"""One ruler for every system we compare against: ``vs_char`` and ``vs_ids``.

Why a second evaluation script
------------------------------
``tools/eval_all.py`` scores a prediction against the *stored label* with four
string-level verdicts, which is the right tool inside a training run but the
wrong one for a cross-system table: GlyphStudio answers with a character
decomposition and we answer with enhanced IDS (stroke programs), so the two
strings are never equal even when they describe the same glyph.
``temp/gs/compare_systems.py`` fixed that by normalising through
``tools.structure.Normalizer``, and this script makes the same ruler a
first-class tool instead of a ``temp/`` script:

    ``vs_char``  the prediction describes the gold character
    ``vs_ids``   the prediction describes the gold label

``vs_ids`` is the column that can be compared with GlyphStudio 0.7432 and
han2ids 0.6218, because it does not reward a dialect: the gold label is one
legal writing of the gold character and no system can score above
``vs_char``.

Input resolution is part of the measurement
-------------------------------------------
The stored holdout images exist at 128 px (``data_codecharts/images``) and at
384 px (``data_hi/images``, re-rendered from the same SVG paths).  A model
trained at 192 px sees a downscaled holdout if it is fed the 128 px file, and
that difference is not noise: ``--source lo`` reproduces the historical 0.6983
row, ``--source hi`` is what a fair comparison against a 224 px system should
look at.  The flag is recorded in the output so a number can never travel
without its source.

Usage
-----
    python -m tools.eval_vs --ckpt temp/gen/res192_best.pt --n 0
    python -m tools.eval_vs --ckpt temp/gen/crop2_best.pt --n 600 --out temp/gen/crop2_vs.json
    python -m tools.eval_vs --ckpt temp/gen/crop2_best.pt --n 600 --source lo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint, load_generator_state
from model.tokenizer import IDSTokenizer
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.structure import Normalizer
from tools.dialect_filter import violates as _dialect_violation


ROOTS = {"hi": Path("data_hi"), "lo": Path("data_codecharts")}


def vocab_for(ckpt: Path) -> Path:
    run = ckpt.stem.rsplit("_", 1)[0]
    for cand in (f"{run}_vocab.txt", "s1_vocab.txt"):
        path = ckpt.parent / cand
        if path.exists():
            return path
    raise SystemExit(f"no vocabulary for {ckpt.name}")


def pool_memory(mem: torch.Tensor, k: int) -> torch.Tensor:
    if k < 2:
        return mem
    side = int(round(mem.shape[1] ** 0.5))
    if side * side != mem.shape[1] or side % k:
        return mem
    grid = mem.transpose(1, 2).reshape(mem.shape[0], mem.shape[2], side, side)
    return torch.nn.functional.avg_pool2d(grid, k).flatten(2).transpose(1, 2)


@torch.no_grad()
def predict(model, tok, gram, images, size, max_len, beam, batch, device, mem_pool, len_alpha=0.0,
            scales=None, dialect_filter=False, dialect_mask=False, bigram_allow=None,
            extras=None, use_bbox=False):
    """Decode each image; ``scales`` > one entry averages the views' distributions.

    A single scale is the production path.  With several, every view is encoded and
    the beam scores each step with the mean of the views' probabilities (the decoder
    averages, not the candidate strings), which is the only form of test-time
    augmentation that does not need a selector -- `tools/tta_eval.py` showed the
    agreement-based selector loses 1.8 points.
    """
    patch = 16 if getattr(model.encoder, "vit", None) is not None else 4
    sides = [max(patch, int(round(size * s / patch)) * patch) for s in (scales or [1.0])]
    out = []
    for s in range(0, len(images), batch):
        chunk = images[s : s + batch]
        mems = []
        for side in sides:
            xb = torch.stack(
                [
                    torch.from_numpy(
                        np.asarray(im.convert("L").resize((side, side), Image.BILINEAR),
                                   dtype=np.float32) / 127.5 - 1.0
                    )[None]
                    for im in chunk
                ]
            ).to(device)
            mems.append(pool_memory(model.encoder(xb), mem_pool))
        # Extra ensemble members see the same tensor: every model in this series is
        # the same 224 px ViT-S, so no second resize is needed.
        extra_mems = []
        for m2, pool2 in (extras or []):
            extra_mems.append([pool_memory(m2.encoder(xb), pool2)])
        seqs = constrained_beam(
            model, None, tok._id_to_token, tok.bos_id, tok.eos_id, beam=beam, max_len=max_len,
            grammar=gram, return_n=beam, len_alpha=len_alpha,
            memory=mems if len(mems) > 1 else mems[0], dialect_mask=dialect_mask,
            bigram_allow=bigram_allow, use_bbox=use_bbox,
            parts=([(model, mems)]
                   + list(zip([m2 for m2, _ in (extras or [])], extra_mems)))
            if extras else None,
        )
        for e in seqs:
            if e and isinstance(e[0], int):
                e = [e]
            texts = [tok.decode(c, strip_special=True) for c in (e or [])]
            if dialect_filter:
                keep = [t for t in texts if not _dialect_violation(t)]
                texts = keep or texts
            out.append(texts)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=600, help="0 = the full 4,405 holdout")
    ap.add_argument("--source", choices=["hi", "lo"], default="hi")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--bigram-mask", action="store_true",
                    help="forbid token pairs the training labels never contain (0/4405 holdout "
                         "gold labels use one, so no correct answer is removed)")
    ap.add_argument("--dialect-mask", action="store_true",
                    help="forbid the operator-before-bracket form inside the beam itself "
                         "(the dialect filter applied during search instead of after it)")
    ap.add_argument("--dialect-filter", action="store_true",
                    help="drop candidates that put a bracket directly after an operator other "
                         "than the two the gold dialect uses (tools/dialect_audit.py); costs "
                         "nothing and cannot remove a correct answer")
    ap.add_argument("--tta-scales", nargs="*", type=float, default=None,
                    help="test-time views; >1 entry averages the per-step distributions. "
                         "e.g. 1.0 1.15 (224 px and 256 px for a 16-px ViT)")
    ap.add_argument("--len-alpha", type=float, default=0.0,
                    help="beam length normalisation: score / len**alpha (0 = raw log-prob)")
    ap.add_argument("--ensemble", default="",
                    help="comma-separated extra checkpoints whose per-step distributions are "
                         "averaged with the primary one (same tokenizer required)")
    ap.add_argument("--out", default="", help="write per-row predictions as JSON here")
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
    load_generator_state(model, ck["model_state_dict"])
    # A checkpoint trained with the layout feature must decode with it, in the mode
    # it was trained in (additive embedding or cross-attention bias).
    model.uses_bbox = bool((ck.get("args") or {}).get("bbox", False))
    model.decoder.bbox_mode = (ck.get("args") or {}).get("bbox_mode", "embed")

    size = a.get("image_size", 128)
    max_len = a.get("max_seq_len", 96)
    mem_pool = int(a.get("mem_pool", 1) or 1)

    extras = []
    for spec in [s for s in args.ensemble.split(",") if s]:
        p2 = Path(spec)
        ck2 = torch.load(p2, map_location=device, weights_only=False)
        tok2 = IDSTokenizer.load_vocab(vocab_for(p2))
        if tok2.vocab_size != tok.vocab_size:
            raise SystemExit(f"{p2}: vocabulary size {tok2.vocab_size} != {tok.vocab_size}")
        m2 = IDSOCRModel(
            vocab_size=tok2.vocab_size, bos_id=tok2.bos_id, eos_id=tok2.eos_id, pad_id=tok2.pad_id,
            **model_kwargs_from_checkpoint(ck2),
        ).to(device).eval()
        m2.load_state_dict(ck2["model_state_dict"])
        extras.append((m2, int((ck2.get("args") or {}).get("mem_pool", 1) or 1)))
    if extras:
        print(f"ensemble: {ckpt.stem} + " + " + ".join(str(i) for i in range(len(extras))), flush=True)
    root = ROOTS[args.source]
    rows = [json.loads(l) for l in (root / "labels_extj.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if args.n:
        rows = rows[: args.n]
    images = [Image.open(root / "images" / r["file"]) for r in rows]
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    bigram_allow = None
    if args.bigram_mask:
        from tools.dialect_bigram import build_bigram_allow

        bigram_allow = build_bigram_allow("data_hi/labels_c150.jsonl", tok)
        print(f"bigram mask: {int(bigram_allow.sum())} allowed pairs", flush=True)
    norm = Normalizer.with_labels(root / "labels_extj.jsonl")

    t0 = time.time()
    preds = predict(model, tok, gram, images, size, max_len, args.beam, args.batch, device,
                    mem_pool, len_alpha=args.len_alpha, scales=args.tta_scales,
                    dialect_filter=args.dialect_filter, dialect_mask=args.dialect_mask,
                    bigram_allow=bigram_allow, extras=extras,
                    use_bbox=bool(a.get("bbox", False)))

    hits_char = hits_ids = hits_exact = hits_any_char = hits_any_ids = 0
    dump = []
    for r, cands in zip(rows, preds):
        pred = cands[0] if cands else ""
        c = bool(pred) and bool(norm.same(pred, r["composed"]))
        i = bool(pred) and bool(norm.same(pred, r["ids"]))
        hits_char += c
        hits_ids += i
        hits_exact += pred == r["ids"]
        hits_any_char += any(norm.same(p, r["composed"]) for p in cands if p)
        hits_any_ids += any(norm.same(p, r["ids"]) for p in cands if p)
        dump.append({"file": r["file"], "gold": r["ids"], "composed": r["composed"],
                     "pred": pred, "cands": cands, "vs_char": c, "vs_ids": i})
    n = len(rows)
    print(
        f"{ckpt.stem}  src={args.source}  px={size}  beam={args.beam}  n={n}  "
        f"vs_char={hits_char / n:.4f}  vs_ids={hits_ids / n:.4f}  exact={hits_exact / n:.4f}  "
        f"any_char={hits_any_char / n:.4f}  any_ids={hits_any_ids / n:.4f}  "
        f"({time.time() - t0:.0f}s)",
        flush=True,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
        print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
