"""One evaluation loop, both reference strings: the only comparable Ext J table.

Why this exists
---------------
Two evaluations of the *same* checkpoint on the *same* images disagreed by up to
19 points, because they use different reference strings:

``rt``    the trainer's ``eval_split``: gold = ``decode(encode(label))``
``raw``   ``eval_gen`` and this script:   gold = the stored label

The round trip is lossy -- only 307/400 labels survive it -- so for the rest the
round-tripped reference is a *different* string, and the model, which emits
token sequences, often matches that one exactly.  Neither reference is wrong,
but a number means nothing without the one it was measured against.

There is a second trap: the trainer evaluates ``hold_rows[:eval_samples]``,
i.e. the unshuffled **head** of ``labels_extj.jsonl``, which is 6-10 points
harder than the full set -- in either direction, so it is not sampling noise.
This script always uses the full holdout unless ``--max-samples`` says otherwise.

Every number this prints therefore comes from one run over one sample set, so
the columns are comparable to each other.  See docs/2026-10-26-training-report.md
section 2.4.

Usage
-----
    python -m tools.eval_all                                  # every checkpoint in temp/gen
    python -m tools.eval_all --models s2k_best,s1_best
    python -m tools.eval_all --max-samples 200 --out temp/gen/quick.json

Images are read at the resolution each model was trained on (``data_codecharts``
for 64 px renders, ``data_hi`` for 128 px), because feeding a 64 px model the
384 px source changes what it sees.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint
from model.tokenizer import IDSTokenizer
from tools.eval_gen import SimpleDS
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.metric_audit import trainer_slice
from tools.target_set import same_glyph, token_equal


def score_sample(pred: str, gold: str, tok: IDSTokenizer, max_len: int) -> dict:
    """The four verdicts for one prediction, so the columns stay consistent.

    ``gly_raw``   the string describes the same glyph as the stored label
    ``tok_raw``   the prediction is exactly the label's token sequence
    ``either``    their union -- **this is the accuracy to quote.**  A label whose
                  primitive parameters the tokenizer rewrites (``#(-丿𠃌)`` ->
                  ``[-#(P)#(HSg)]``) has no string a model could emit that passes
                  ``gly_raw``, and that unreachable set is 8.7% of Ext J; a model
                  that emits the label's exact tokens has identified the
                  character as well as the toolkit permits.  Accepting a token
                  match cannot credit another character: the 4,405 holdout labels
                  have 4,298 distinct token sequences and **no** group of
                  different labels shares one (``tools/metric_audit.py
                  --injective``).
    ``strict``    byte equality with the stored label
    """
    rt = tok.decode(tok.encode(gold, max_len=max_len), strip_special=True)
    tok_raw = token_equal(tok, pred, gold, max_len=max_len)
    return {
        "strict": pred == gold,
        "gly_raw": pred == gold or same_glyph(pred, gold),
        "gly_rt": pred == rt or same_glyph(pred, rt),
        "tok_raw": tok_raw,
        "either": pred == gold or same_glyph(pred, gold) or tok_raw,
    }


def _vocab_for(ckpt: Path) -> Path:
    """A run's vocabulary file, falling back to the shared 235-token one."""
    run = ckpt.stem.rsplit("_", 1)[0]
    for cand in (f"{run}_vocab.txt", "s1_vocab.txt"):
        path = ckpt.parent / cand
        if path.exists():
            return path
    raise SystemExit(f"no vocabulary for {ckpt.name}")


def _encode(model, xb: torch.Tensor, mem_pool: int) -> torch.Tensor:
    """Encoder memory, pooled the way the checkpoint was trained.

    A model trained with `--mem-pool k` must be scored with the same pooling, so
    the value travels in the checkpoint rather than in a command-line flag: two
    evaluations of one file cannot disagree about it.
    """
    mem = model.encoder(xb)
    if mem_pool >= 2:
        side = int(round(mem.shape[1] ** 0.5))
        if side * side == mem.shape[1]:
            grid = mem.transpose(1, 2).reshape(mem.shape[0], mem.shape[2], side, side)
            grid = torch.nn.functional.avg_pool2d(grid, mem_pool)
            mem = grid.flatten(2).transpose(1, 2)
    return mem


def evaluate(
    ckpt_path: Path,
    max_samples: int,
    beam: int,
    batch_size: int,
    device,
    eval_slice: int = 0,
    slice_seed: int = 11,
) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(_vocab_for(ckpt_path))
    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        **model_kwargs_from_checkpoint(ck),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    size = a.get("image_size", 128)
    max_len = a.get("max_seq_len", 96)
    mem_pool = int(a.get("mem_pool", 1) or 1)
    root = Path("data_hi") if size >= 128 else Path("data_codecharts")
    rows = [json.loads(ln) for ln in
            (root / "labels_extj.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    if eval_slice:
        # Exactly the rows ``tools/train_gen.py`` reports as "EXT J", so a
        # training log and this table can be read against each other.
        keep = trainer_slice(eval_slice, slice_seed, len(rows))
        rows = [r for i, r in enumerate(rows) if i in keep]
    if max_samples:
        rows = rows[:max_samples]
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)

    n = eq_raw = eq_rt = st_raw = b4_raw = b4_rt = tok_raw = either = b4_either = 0
    t0 = time.time()
    for images, golds in DataLoader(SimpleDS(rows, root / "images", size),
                                    batch_size=batch_size, num_workers=4):
        images = images.to(device)
        seqs = constrained_beam(
            model, images, tok._id_to_token, tok.bos_id, tok.eos_id, beam=beam,
            max_len=max_len, grammar=gram, return_n=beam, memory=_encode(model, images, mem_pool),
        )
        for cands, gold in zip(seqs, golds):
            if cands and isinstance(cands[0], int):
                cands = [cands]
            texts = [tok.decode(c, strip_special=True) for c in cands]
            pred = texts[0]
            rt = tok.decode(tok.encode(gold, max_len=max_len), strip_special=True)
            sc = score_sample(pred, gold, tok, max_len)
            n += 1
            st_raw += sc["strict"]
            eq_raw += sc["gly_raw"]
            eq_rt += sc["gly_rt"]
            tok_raw += sc["tok_raw"]
            either += sc["either"]
            b4_raw += any(t == gold or same_glyph(t, gold) for t in texts if t)
            b4_rt += any(t == rt or same_glyph(t, rt) for t in texts if t)
            # The search ceiling: a perfect reranker can only pick from the beam.
            # This bounds every decoder-side idea -- reranking, beam tricks, a
            # verifier -- no matter how good the verifier is.
            b4_either += any(score_sample(t, gold, tok, max_len)["either"] for t in texts if t)
    del model
    torch.cuda.empty_cache()
    return {
        "model": ckpt_path.stem,
        "epoch": ck.get("epoch"),
        "tokens": (size // a.get("patch_size", 4)) ** 2 if a.get("enc_stages") == 1 else None,
        "n": n,
        "gly_raw": eq_raw / n,
        "gly_rt": eq_rt / n,
        "tok_raw": tok_raw / n,
        "either": either / n,
        "strict_raw": st_raw / n,
        "beam4_raw": b4_raw / n,
        "beam4_rt": b4_rt / n,
        "beam4_either": b4_either / n,
        "seconds": round(time.time() - t0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="comma-separated run names, e.g. s2k_best,s1_best")
    ap.add_argument("--glob", default="temp/gen/*_best.pt")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = the full 4,405 holdout")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="", help="write the rows as JSON here")
    ap.add_argument("--eval-slice", type=int, default=0,
                    help="score exactly the rows the trainer evaluates (0 = off)")
    ap.add_argument("--slice-seed", type=int, default=11)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)

    if args.models:
        paths = [Path("temp/gen") / f"{m.strip()}.pt" for m in args.models.split(",") if m.strip()]
    else:
        paths = sorted(Path().glob(args.glob))
    if not paths:
        raise SystemExit("no checkpoints matched")

    print(f"{'model':14s} {'epoch':>5s} {'n':>5s} {'gly_raw':>7s} {'gly_rt':>7s} "
          f"{'tok_raw':>7s} {'either':>7s} {'beam4_raw':>9s} {'beam4_rt':>9s} "
          f"{'b4_either':>9s} {'secs':>5s}", flush=True)
    results = []
    for path in paths:
        r = evaluate(path, args.max_samples, args.beam, args.batch_size, device,
                     eval_slice=args.eval_slice, slice_seed=args.slice_seed)
        results.append(r)
        print(f"{r['model']:14s} {r['epoch']!s:>5s} {r['n']:5d} {r['gly_raw']:7.4f} "
              f"{r['gly_rt']:7.4f} {r['tok_raw']:7.4f} {r['either']:7.4f} "
              f"{r['beam4_raw']:9.4f} {r['beam4_rt']:9.4f} "
              f"{r['beam4_either']:9.4f} {r['seconds']:5d}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
