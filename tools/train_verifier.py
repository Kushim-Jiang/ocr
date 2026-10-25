"""Cross-encoder verifier: rescore the retrieval model's top-k candidates.

The retrieval model reaches top-1 0.9975 / top-3 1.0000 on Ext J: the correct
answer is always among a handful of candidates, but a bilinear (dot-product)
score cannot always rank it first.  This trains a small cross-encoder on top of
the frozen encoders:

    score(image, ids) = MLP([z_i, z_t, z_i*z_t, |z_i - z_t|])

trained on hard negatives mined from the training blocks, i.e. exactly the
characters the retrieval model confuses.  Nothing about Ext J is used.

Usage::

    python -m tools.train_verifier --ckpt checkpoints/retrieval_s96.pt --size 96
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.eval_retrieval import encode_with_vocab, load_member
from tools.retrieval_ids import build_index


class Verifier(nn.Module):
    def __init__(self, dim: int = 256, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, zi, zt):
        f = torch.cat([zi, zt, zi * zt, (zi - zt).abs()], dim=-1)
        return self.net(f).squeeze(-1)


@torch.no_grad()
def encode_images(img_enc, arr, device, size: int, batch: int = 512):
    out = []
    for s in range(0, len(arr), batch):
        xb = torch.from_numpy(np.ascontiguousarray(arr[s : s + batch])).float().to(device)
        out.append(img_enc(xb.unsqueeze(1)))
    return torch.cat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/retrieval_s96.pt")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--legacy", type=int, default=0)
    ap.add_argument("--root", default="data_codecharts")
    ap.add_argument("--train-labels", default="labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--cache", default="temp/retr")
    ap.add_argument("--max-seq", type=int, default=64)
    ap.add_argument("--hard-negs", type=int, default=3)
    ap.add_argument("--max-images", type=int, default=150000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="checkpoints/verifier.pt")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    root, cache = Path(args.root), Path(args.cache)

    tr_arr, tr_ci, tr_meta = build_index(root, args.train_labels, args.size, cache / f"train_{args.size}.npy")
    ho_arr, ho_ci, ho_meta = build_index(root, args.holdout_labels, args.size, cache / f"extj_{args.size}.npy")
    img_enc, txt_enc, vocab = load_member(args.ckpt, device, args.width, args.depth)
    print(f"train imgs {len(tr_ci)} chars {len(tr_meta['chars'])} | extj imgs {len(ho_ci)} chars {len(ho_meta['chars'])}")

    tr_text, tr_mask = encode_with_vocab(tr_meta["ids"], vocab, args.max_seq, bool(args.legacy))
    ho_text, ho_mask = encode_with_vocab(ho_meta["ids"], vocab, args.max_seq, bool(args.legacy))
    tr_text, tr_mask = tr_text.to(device), tr_mask.to(device)
    ho_text, ho_mask = ho_text.to(device), ho_mask.to(device)

    print("encoding training images ...")
    t0 = time.time()
    if args.max_images and args.max_images < len(tr_ci):
        rng = np.random.RandomState(0)
        sel = rng.choice(len(tr_ci), args.max_images, replace=False)
        sel.sort()
        sub_arr = tr_arr[sel]
        sub_ci = tr_ci[sel]
    else:
        sub_arr, sub_ci = tr_arr, tr_ci
    zi_tr = encode_images(img_enc, sub_arr, device, args.size)
    print(f"  {len(zi_tr)} images in {time.time()-t0:.0f}s")

    print("encoding training texts ...")
    with torch.no_grad():
        zt_tr = txt_enc(tr_text, tr_mask)

    # mine hard negatives
    print("mining hard negatives ...")
    truth = torch.from_numpy(np.asarray(sub_ci)).to(device)
    pairs_i = [zi_tr]
    pairs_t = [zt_tr[truth]]
    labels = [torch.ones(len(zi_tr), device=device)]
    k = args.hard_negs
    for s in range(0, len(zi_tr), 4096):
        sim = zi_tr[s : s + 4096] @ zt_tr.t()
        sim[torch.arange(sim.shape[0], device=device), truth[s : s + 4096]] = -1e4
        top = sim.topk(k, dim=1).indices
        for j in range(k):
            pairs_t.append(zt_tr[top[:, j]])
            pairs_i.append(zi_tr[s : s + 4096])
            labels.append(torch.zeros(sim.shape[0], device=device))
    ZI = torch.cat(pairs_i)
    ZT = torch.cat(pairs_t)
    Y = torch.cat(labels)
    print(f"  {len(Y)} pairs ({int(Y.sum())} positive)")

    model = Verifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(Y) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps))
    perm = torch.randperm(len(Y), device=device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        idx = torch.randperm(len(Y), device=device)
        correct = total = 0
        run = 0.0
        for s in range(0, len(idx) - args.batch, args.batch):
            b = idx[s : s + args.batch]
            logit = model(ZI[b], ZT[b])
            loss = F.binary_cross_entropy_with_logits(logit, Y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * len(b)
            total += len(b)
            correct += ((logit > 0).float() == Y[b]).sum().item()
        print(f"epoch {epoch}: loss {run/total:.4f} pair-acc {correct/total:.4f}", flush=True)
    del perm

    # ── evaluate on Ext J: rerank top-k ────────────────────────────
    model.eval()
    with torch.no_grad():
        zi_ho = encode_images(img_enc, ho_arr, device, args.size)
        zt_ho = txt_enc(ho_text, ho_mask)
        sim = zi_ho @ zt_ho.t()
        ho_truth = torch.from_numpy(np.asarray(ho_ci)).to(device)
        for K in (1, 3, 5, 10):
            top = sim.topk(K, dim=1).indices
            base = (top[:, 0] == ho_truth).float().mean().item()
            oracle = (top == ho_truth[:, None]).any(1).float().mean().item()
            # rescore the K candidates with the verifier
            B = zi_ho.shape[0]
            scores = torch.empty(B, K, device=device)
            for j in range(K):
                scores[:, j] = model(zi_ho, zt_ho[top[:, j]])
            picked = top[torch.arange(B, device=device), scores.argmax(1)]
            rer = (picked == ho_truth).float().mean().item()
            print(f"  top-{K:2d}: retrieval {base:.4f}   oracle {oracle:.4f}   +verifier {rer:.4f}")

        top = sim.topk(5, dim=1).indices
        scores = torch.stack([model(zi_ho, zt_ho[top[:, j]]) for j in range(5)], 1)
        picked = top[torch.arange(len(top), device=device), scores.argmax(1)]
        n_err = int((picked != ho_truth).sum())
        print(f"\nExt J final: {1 - n_err/len(ho_truth):.4f}  ({n_err} errors / {len(ho_truth)})")

    torch.save({"state_dict": model.state_dict(), "dim": 256}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
