"""Ensemble generative IDS checkpoints without training anything.

Every run here shares the same 235-token vocabulary and the same architecture
(modulo ``enc_window``), so their outputs are directly comparable and a
probability average is well defined.  Two models that were trained on the same
data will largely agree, so the honest expectation is small -- but it costs no
training and it is the only lever left that cannot hurt the single-model result.

Method, for each image:

1. decode ``beam`` candidates with every model;
2. pool the candidates, deduplicated by canonical form so the ensemble is not
   voting between spellings the metric cannot tell apart;
3. score every pooled candidate under every model by teacher-forced
   ``log p(candidate | image)`` and average the scores;
4. take the argmax and score it with the project metric (``either``).

Averaging *scores over a shared pool* rather than averaging logits is deliberate:
the models can differ in memory-token count, so their distributions do not have to
line up, only their opinion of the same string.

Usage::

    python -m tools.ensemble_gen --models s2k_best,pos1_best,style1_best --max-samples 600
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint
from model.tokenizer import IDSTokenizer
from tools.eval_all import score_sample
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.target_set import canonical_form
from tools.train_gen import _trim_pad


def load_model(ckpt: Path, tok: IDSTokenizer, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        **model_kwargs_from_checkpoint(ck),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck.get("args") or {}


@torch.no_grad()
def seq_logp(model, tok, memory, texts: list[str], max_len: int) -> list[float]:
    """Teacher-forced ``log p(text | image)`` for each text under one model."""
    seqs = [_trim_pad(tok.encode(t, max_len=max_len), tok.pad_id) for t in texts]
    width = max(len(s) for s in seqs) - 1
    inp = torch.full((len(seqs), width), tok.pad_id, dtype=torch.long, device=memory.device)
    tgt = torch.full((len(seqs), width), tok.pad_id, dtype=torch.long, device=memory.device)
    live = torch.zeros((len(seqs), width), dtype=torch.bool, device=memory.device)
    for i, s in enumerate(seqs):
        inp[i, : len(s) - 1] = torch.tensor(s[:-1], device=memory.device)
        tgt[i, : len(s) - 1] = torch.tensor(s[1:], device=memory.device)
        live[i, : len(s) - 1] = True
    logits = model.decoder(inp, memory.expand(len(seqs), -1, -1))
    nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
    ).view(len(seqs), -1)
    return (-(nll * live).sum(dim=1)).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="s2k_best,pos1_best,style1_best")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = IDSTokenizer.load_vocab(Path("temp/gen/s1_vocab.txt"))
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    models = []
    for name in names:
        model, a = load_model(Path("temp/gen") / f"{name}.pt", tok, device)
        # Every member must accept the same image resolution, or the comparison is
        # between different inputs rather than different models.
        models.append((name, model, a.get("image_size", 128), a.get("max_seq_len", 96)))
    sizes = {s for _, _, s, _ in models}
    if len(sizes) != 1:
        raise SystemExit(f"models disagree on image size: {sizes}; ensembling them compares inputs")
    size = sizes.pop()
    max_len = max(ml for _, _, _, ml in models)
    print(f"ensembling {names} at {size}px, beam {args.beam}", flush=True)

    root = Path("data_hi")
    rows = [
        json.loads(line)
        for line in (root / "labels_extj.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if args.max_samples:
        rows = rows[: args.max_samples]
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    hits = {n: 0 for n in names}
    ens = 0
    n = 0
    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start : start + args.batch_size]
        imgs = torch.stack([
            tf(Image.open(root / "images" / r["file"]).convert("L")) for r in chunk
        ]).to(device)
        per_model_cands: dict[str, list[list[str]]] = {}
        for name, model, _, ml in models:
            seqs = constrained_beam(
                model, imgs, tok._id_to_token, tok.bos_id, tok.eos_id, beam=args.beam,
                max_len=ml, grammar=gram, return_n=args.beam,
            )
            texts_per_row = []
            for cands in seqs:
                if cands and isinstance(cands[0], int):
                    cands = [cands]
                texts_per_row.append([tok.decode(c, strip_special=True) for c in cands])
            per_model_cands[name] = texts_per_row

        for i, row in enumerate(chunk):
            gold = row["ids"]
            for name in names:
                if any(score_sample(t, gold, tok, max_len)["either"]
                       for t in per_model_cands[name][i] if t):
                    hits[name] += 1
            pool: dict[str, str] = {}
            for name in names:
                for t in per_model_cands[name][i]:
                    if t:
                        pool.setdefault(canonical_form(t), t)
            if not pool:
                n += 1
                continue
            texts = list(pool.values())
            totals = [0.0] * len(texts)
            for _, model, _, ml in models:
                memory = model.encoder(imgs[i : i + 1])
                for j, lp in enumerate(seq_logp(model, tok, memory, texts, ml)):
                    totals[j] += lp
            best = texts[max(range(len(texts)), key=lambda j: totals[j])]
            ens += score_sample(best, gold, tok, max_len)["either"]
            n += 1
        if (start // args.batch_size) % 10 == 0:
            print(f"  {n}/{len(rows)}", flush=True)

    print(f"\nn {n}  beam {args.beam}")
    for name in names:
        print(f"  {name:14s} beam-{args.beam} either {hits[name] / n:.4f}")
    print(f"  {'ENSEMBLE':14s} top-1 either      {ens / n:.4f}")


if __name__ == "__main__":
    main()
