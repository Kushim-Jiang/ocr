"""Evaluate and ensemble the retrieval models on held-out Ext J; analyse errors.

The retrieval models reach top-1 ~0.997 and top-5 1.000, so the remaining work
is choosing among a handful of candidates.  This tool:

* reports top-k, and dumps the failing cases with their candidate lists;
* ensembles several checkpoints by averaging cosine similarity, which is the
  cheapest way to remove the last few errors when the members differ in input
  resolution / seed.

Usage::

    python -m tools.eval_retrieval --ckpts checkpoints/retrieval.pt checkpoints/retrieval_s96.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer
from tools.retrieval_ids import ImgEncoder, TextEncoder, build_index


def load_member(path: str, device: str, width: int, depth: int):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    vocab: dict[str, int] = dict(ck["vocab"])
    img = ImgEncoder(ck["dim"], width=width, depth=depth)
    txt = TextEncoder(len(vocab), ck["dim"])
    img.load_state_dict(ck["img"])
    txt.load_state_dict(ck["txt"])
    return img.to(device).eval(), txt.to(device).eval(), vocab


def encode_with_vocab(strings: list[str], vocab: dict[str, int], max_seq: int, legacy_special: bool = False):
    """Encode with the checkpoint's own vocabulary, using the real tokenizer.

    Re-implementing tokenisation here produced different token ids from
    training and dropped accuracy from 0.997 to 0.810, so the tokenizer is
    rebuilt from the checkpoint's id-ordered token list instead.

    ``legacy_special`` reproduces an earlier bug in the training script, which
    wrapped sequences with the literal ids 1 and 2 (EOS and PAD) instead of the
    tokenizer's BOS/EOS.  Checkpoints trained before the fix need this to be
    evaluated faithfully.
    """
    ordered = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    tok = IDSTokenizer._from_ordered_tokens(ordered)
    bos, eos = (1, 2) if legacy_special else (tok.bos_id, tok.eos_id)
    texts = torch.zeros((len(strings), max_seq), dtype=torch.long)
    masks = torch.zeros((len(strings), max_seq), dtype=torch.bool)
    for i, s in enumerate(strings):
        t = tok.tokenize(s)[: max_seq - 2]
        ids = [bos] + [tok._token_to_id.get(x, tok._token_to_id["<UNK>"]) for x in t] + [eos]
        texts[i, : len(ids)] = torch.tensor(ids)
        masks[i, : len(ids)] = True
    return texts, masks


def candidate_list(root: Path, labels: str):
    """Character inventory to discriminate among: ``(chars, ids, char -> index)``.

    Only the text side is needed; the candidate images are never read.
    """
    chars: list[str] = []
    ids: list[str] = []
    index: dict[str, int] = {}
    for ln in (root / labels).read_text(encoding="utf-8").splitlines():
        if not ln:
            continue
        row = json.loads(ln)
        char, ids_str = row.get("composed"), row.get("ids")
        if char and ids_str and char not in index:
            index[char] = len(chars)
            chars.append(char)
            ids.append(ids_str)
    return chars, ids, index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["checkpoints/retrieval.pt"])
    ap.add_argument("--root", default="data_codecharts")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--candidates", default="",
                    help="labels file whose distinct characters form the candidate list "
                         "(default: the holdout inventory, i.e. only Ext J). Pass "
                         "labels.jsonl to discriminate among the full character set, "
                         "which is the setting a closed-set classifier is scored in.")
    ap.add_argument("--cache", default="temp/retr")
    ap.add_argument("--sizes", nargs="*", type=int, default=None, help="Input size per checkpoint")
    ap.add_argument("--widths", nargs="*", type=int, default=None, help="Encoder width per checkpoint")
    ap.add_argument("--depths", nargs="*", type=int, default=None)
    ap.add_argument("--max-seq", type=int, default=64)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--json", default="temp/retrieval_eval.json")
    ap.add_argument("--legacy", nargs="*", type=int, default=None,
                    help="Per-checkpoint flag: 1 = old hardcoded BOS/EOS ids")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(args.root)
    cache = Path(args.cache)

    _, ho_ci, ho_meta = build_index(root, args.holdout_labels, 80, cache / "extj_80.npy")
    if args.candidates:
        cand_chars, cand_ids, cand_index = candidate_list(root, args.candidates)
        gold_chars = [ho_meta["chars"][int(i)] for i in ho_ci]
        missing = sorted({c for c in gold_chars if c not in cand_index})
        if missing:
            raise SystemExit(f"{len(missing)} holdout characters absent from {args.candidates}: {''.join(missing[:10])}")
        truth = np.array([cand_index[c] for c in gold_chars])
        ho_text_strings = cand_ids
        print(f"candidates: {len(cand_chars)} characters from {args.candidates}")
    else:
        cand_chars, cand_ids = ho_meta["chars"], ho_meta["ids"]
        truth = np.array(ho_ci)
        ho_text_strings = cand_ids
        print(f"candidates: {len(cand_chars)} characters from {args.holdout_labels} (holdout inventory)")

    tok = None
    texts = masks = None
    sims = []
    for i, p in enumerate(args.ckpts):
        size = args.sizes[i] if args.sizes else 80
        width = args.widths[i] if args.widths else 24
        depth = args.depths[i] if args.depths else 5
        arr, _, _ = build_index(root, args.holdout_labels, size, cache / f"extj_{size}.npy")
        img_enc, txt_enc, vocab = load_member(p, device, width, depth)
        legacy = bool(args.legacy[i]) if args.legacy else False
        texts, masks = encode_with_vocab(ho_text_strings, vocab, args.max_seq, legacy)
        texts, masks = texts.to(device), masks.to(device)
        with torch.no_grad():
            zt = txt_enc(texts, masks)
            b = []
            for s in range(0, len(truth), 512):
                xb = torch.from_numpy(np.ascontiguousarray(arr[s : s + 512])).float().to(device)
                b.append(img_enc(xb.unsqueeze(1)))
            zi = torch.cat(b)
            S = (zi @ zt.t()).cpu()
        sims.append(S)
        topk = S.topk(10, dim=1).indices
        acc = [(topk[:, :k] == torch.from_numpy(truth)[:, None]).any(1).float().mean().item() for k in (1, 3, 5, 10)]
        print(f"{Path(p).name:24s} top1 {acc[0]:.4f}  top3 {acc[1]:.4f}  top5 {acc[2]:.4f}  top10 {acc[3]:.4f}")

    if len(sims) > 1:
        S = torch.stack(sims).mean(0)
        topk = S.topk(10, dim=1).indices
        acc = [(topk[:, :k] == torch.from_numpy(truth)[:, None]).any(1).float().mean().item() for k in (1, 3, 5, 10)]
        print(f"{'ENSEMBLE':24s} top1 {acc[0]:.4f}  top3 {acc[1]:.4f}  top5 {acc[2]:.4f}  top10 {acc[3]:.4f}")
    else:
        S = sims[0]
        topk = S.topk(10, dim=1).indices

    # error analysis
    topk_np = topk.numpy()
    fails = np.where(topk_np[:, 0] != truth)[0]
    print(f"\n{len(fails)} top-1 errors out of {len(truth)}")
    # how often is the truth in top-5 when top-1 is wrong
    in_top5 = sum(1 for i in fails if truth[i] in topk_np[i, :5])
    print(f"  of those, truth still in top-5: {in_top5}/{len(fails)}")

    samples = []
    for i in fails[:25]:
        samples.append(
            {
                "file": cand_chars[int(truth[i])],
                "true_ids": cand_ids[int(truth[i])],
                "pred_ids": cand_ids[int(topk_np[i, 0])],
                "cands": [cand_ids[int(c)] for c in topk_np[i, :5]],
                "scores": [round(float(S[i, c]), 4) for c in topk_np[i, :5]],
            }
        )
    out = {"top1": acc[0], "top5": acc[2], "n_errors": int(len(fails)), "errors": samples}
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for s in samples[:8]:
        print(f"  {s['file']}  pred={s['pred_ids']}  true={s['true_ids']}")
        print(f"      scores {s['scores']}")


if __name__ == "__main__":
    main()

