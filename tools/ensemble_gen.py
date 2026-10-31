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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint
from model.tokenizer import IDSTokenizer
from tools.eval_all import score_sample
from tools.eval_gen import SimpleDS
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.metric_audit import trainer_slice
from tools.target_set import canonical_form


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
def seq_logp(model, tok, memory, seqs: list[list[int]], max_len: int) -> list[float]:
    """Teacher-forced ``log p(tokens | image)`` for each *token sequence*.

    Takes token ids rather than strings on purpose.  ``decode`` then ``encode`` is
    lossy on 23% of labels (``decode(encode(x)) != x``), so re-scoring a decoded
    candidate scores a *different* sequence -- and systematically favours the
    short, round-trip-friendly (i.e. common, usually wrong) ones.  An ensemble that
    loses four points to that bug looks exactly like "the models do not
    complement each other", which is what made it worth chasing down.
    """
    seqs = [s for s in seqs]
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
    ap.add_argument("--slice-seed", type=int, default=11)
    ap.add_argument("--skip-b1", action="store_true",
                    help="skip the extra beam-1 decode (halves runtime, drops b1_* rules)")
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
        # Exactly the rows eval_all --eval-slice scores, so a number from here can be
        # read against the single-model table.  Taking rows[:N] instead is a
        # different, easier/harder 200 rows and is worth several points.
        keep = trainer_slice(args.max_samples, args.slice_seed, len(rows))
        rows = [r for i, r in enumerate(rows) if i in keep]
    ds = SimpleDS(rows, root / "images", size)
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)

    # Every combination rule is scored on exactly the same pool in exactly the same
    # pass, so the table below is a like-for-like comparison.  Rules:
    #   <model>     argmax of that model's own log p over the pool
    #   mean        mean log p across members            (geometric mean of probs)
    #   mean_norm   the same, divided by candidate length (removes the length prior,
    #               which otherwise makes every rule prefer short candidates)
    #   mix         sum of true sequence probabilities
    #   mix_norm    sum of length-normalised probabilities
    rules = (
        list(names)
        + [f"{n}_norm" for n in names]
        + [f"b1_{n}" for n in names]
        + ["beamfirst", "mean", "mean_norm", "mix", "mix_norm"]
    )
    hits = {r: 0 for r in rules}
    beam4 = {name: 0 for name in names}
    agree = {r: 0 for r in rules}
    pool_hit = 0
    n = 0
    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start : start + args.batch_size]
        imgs = torch.stack([ds[j][0] for j in range(start, start + len(chunk))]).to(device)
        mems = {name: model.encoder(imgs) for name, model, _, _ in models}
        per_model_cands: dict[str, list[list[tuple[list[int], str]]]] = {}
        # Also decode each member with beam 1.  The project's quoted top-1 number
        # comes from a beam-1 search, which is a *different* search from the head of
        # the beam-4 list (that list gets reordered by the diversity filter), so
        # without this the ensemble would be scored against the wrong reference.
        per_model_b1: dict[str, list[str]] = {}
        for name, model, _, ml in models:
            seqs = constrained_beam(
                model, imgs, tok._id_to_token, tok.bos_id, tok.eos_id, beam=args.beam,
                max_len=ml, grammar=gram, return_n=args.beam, memory=mems[name],
            )
            per_row = []
            for cands in seqs:
                if cands and isinstance(cands[0], int):
                    cands = [cands]
                per_row.append([(list(c), tok.decode(c, strip_special=True)) for c in cands])
            per_model_cands[name] = per_row
            if args.skip_b1:
                per_model_b1[name] = [per_row[i][0][1] for i in range(len(chunk))]
                continue
            b1 = constrained_beam(
                model, imgs, tok._id_to_token, tok.bos_id, tok.eos_id, beam=1,
                max_len=ml, grammar=gram, return_n=1, memory=mems[name],
            )
            per_model_b1[name] = [tok.decode(c, strip_special=True) for c in b1]

        for i, row in enumerate(chunk):
            gold = row["ids"]
            for name in names:
                if any(score_sample(t, gold, tok, max_len)["either"]
                       for _, t in per_model_cands[name][i] if t):
                    beam4[name] += 1
            # Deduplicate by canonical form so the vote is not split between
            # spellings the metric cannot tell apart, but keep the token ids that
            # produced each candidate -- scoring the decoded string would score a
            # different sequence (decode/encode is lossy on 23% of labels).
            pool: dict[str, tuple[list[int], str]] = {}
            for name in names:
                for tok_ids, t in per_model_cands[name][i]:
                    if t:
                        pool.setdefault(canonical_form(t), (tok_ids, t))
            if not pool:
                n += 1
                continue
            seqs = [v[0] for v in pool.values()]
            texts = [v[1] for v in pool.values()]
            lens = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.float64)
            # Each model's log p for *every* pooled candidate, teacher forced from
            # the token ids.  Two earlier versions of this tool scored the decoded
            # string instead, which is a different sequence on 23% of labels, and
            # one summed a renormalised softmax over the pool, which with <=8
            # candidates is effectively one-hot -- measured on a 24-row probe, that
            # ensemble picked one of the two members' top-1 every single time and
            # never a third candidate, i.e. it was not an ensemble at all.
            lps = {}
            for name, model, _, ml in models:
                memory = mems[name][i : i + 1]
                lps[name] = torch.tensor(
                    seq_logp(model, tok, memory, seqs, ml), dtype=torch.float64
                )
            mat = torch.stack([lps[name] for name in names])

            # The union ceiling: is the right answer anywhere in the pooled
            # candidates?  No reranker, however good, can beat this number, so it
            # is what decides whether ensembling (or any scoring work) is worth
            # pursuing at all.
            pool_hit += any(score_sample(t, gold, tok, max_len)["either"] for t in texts)

            def pick(score):
                return texts[int(score.argmax())]

            cand = {
                **{name: pick(lps[name]) for name in names},
                **{f"{name}_norm": pick(lps[name] / lens) for name in names},
                **{f"b1_{name}": per_model_b1[name][i] for name in names},
                # The beam's own first candidate, in the order the beam produced.
                # Both members sort on a length-normalised score, so this is the
                # reference the single-model numbers in eval_all come from; if the
                # raw-sum argmax above disagrees with it the rest of the table is
                # measuring my re-scorer, not the ensemble.
                "beamfirst": per_model_cands[names[0]][i][0][1],
                "mean": pick(mat.mean(0)),
                "mean_norm": pick((mat / lens).mean(0)),
                "mix": pick(torch.exp(mat).sum(0)),
                "mix_norm": pick(torch.exp(mat / lens).sum(0)),
            }
            for r in rules:
                hits[r] += score_sample(cand[r], gold, tok, max_len)["either"]
                agree[r] += cand[r] == cand[names[0]]
            n += 1
        if (start // args.batch_size) % 10 == 0:
            print(f"  {n}/{len(rows)}", flush=True)

    print(f"\nn {n}  beam {args.beam}  pool<= {args.beam * len(names)}")
    print(f"  {'rule':14s} top-1 either   same-as-{names[0]}")
    for r in rules:
        print(f"  {r:14s} {hits[r] / n:.4f}        {agree[r] / n:.4f}")
    for name in names:
        print(f"  [{name}] beam-{args.beam} either (ceiling) {beam4[name] / n:.4f}")
    print(f"  [union]  pool either (ceiling) {pool_hit / n:.4f}")


if __name__ == "__main__":
    main()
