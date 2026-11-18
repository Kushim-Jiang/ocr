"""Train the verifier on the generator's own beam alternatives.

Each row is one image, its gold label and the non-equivalent spellings the beam
produced.  The verifier learns to put the gold first; at decode time it replaces the
generator's likelihood ranking with its own.  That is where the headroom is: rank-1
`vs_char` is 0.9319 while the beam-4 pool holds an equivalent answer for 0.9607.

The objective is a single cross-entropy over the batch: for image *i* the gold sits at
column ``i*K`` of a score matrix that also contains every other image's alternatives,
so the verifier has to prefer the right *spelling* and reject labels that belong to
other glyphs.

    python -m tools.train_verifier --pairs temp/gen/rerank_train.jsonl --epochs 3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint  # noqa: E402
from model.tokenizer import IDSTokenizer  # noqa: E402


class LabelEncoder(nn.Module):
    def __init__(self, vocab: int, dim: int = 256, depth: int = 2, heads: int = 4, max_len: int = 96):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.0, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.body = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor, pad: int) -> torch.Tensor:
        mask = ids.eq(pad)
        x = self.embed(ids) + self.pos[:, : ids.shape[1]]
        h = self.norm(self.body(x, src_key_padding_mask=mask))
        keep = (~mask).float().unsqueeze(-1)
        return (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)


class Verifier(nn.Module):
    """Score (image, label) pairs; the image side is the frozen generator encoder."""

    def __init__(self, encoder: nn.Module, vocab: int, dim: int = 256):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.text = LabelEncoder(vocab, dim=dim)
        self.img_proj = nn.Linear(dim, dim)
        self.txt_proj = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def image_vec(self, xb: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            mem = self.encoder(xb)
        return self.img_proj(mem.mean(1))

    def text_vec(self, ids: torch.Tensor, pad: int) -> torch.Tensor:
        return self.txt_proj(self.text(ids, pad))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="temp/gen/rerank_train.jsonl")
    ap.add_argument("--gen", default="temp/gen/vitprim2_best.pt")
    ap.add_argument("--vocab", default="temp/gen/s1_vocab_prim.txt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16, help="images per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--holdout", type=int, default=1500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="temp/gen/verifier.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = IDSTokenizer.load_vocab(Path(args.vocab))
    ck = torch.load(args.gen, map_location=device, weights_only=False)
    gen = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                      pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    gen.load_state_dict(ck["model_state_dict"])

    rows = [json.loads(l) for l in Path(args.pairs).read_text(encoding="utf-8").splitlines() if l]
    if args.limit:
        rows = rows[: args.limit]
    random.Random(0).shuffle(rows)
    hold, train = rows[: args.holdout], rows[args.holdout :]
    print(f"{len(train)} train / {len(hold)} holdout pairs", flush=True)

    model = Verifier(gen.encoder, tok.vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = max(1, len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps * args.epochs,
                                                pct_start=0.1)
    pad = tok.pad_id

    def encode(texts: list[str]) -> torch.Tensor:
        ids = [tok.encode(t, max_len=96) for t in texts]
        width = max(len(s) for s in ids)
        lb = torch.full((len(ids), width), pad, dtype=torch.long)
        for i, s in enumerate(ids):
            lb[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return lb.to(device)

    def image_batch(chunk: list[dict]) -> torch.Tensor:
        xs = []
        for r in chunk:
            a = np.asarray(Image.open(r["file"]).convert("L").resize(
                (args.image_size, args.image_size), Image.BILINEAR), dtype=np.float32)
            xs.append(torch.from_numpy(a / 127.5 - 1.0)[None])
        return torch.stack(xs).to(device)

    def step_loss(chunk: list[dict]) -> tuple[torch.Tensor, int]:
        xb = image_batch(chunk)
        iv = F.normalize(model.image_vec(xb), dim=-1)
        texts, k = [], 0
        for r in chunk:
            cands = [r["gold"]] + r["cands"][:3]
            k = max(k, len(cands))
        for r in chunk:
            cands = ([r["gold"]] + r["cands"][:3])
            cands = cands + [r["gold"]] * (k - len(cands))  # pad a short list with its own gold
            texts.extend(cands)
        tv = F.normalize(model.text_vec(encode(texts), pad), dim=-1)
        logits = model.logit_scale.exp() * iv @ tv.T
        target = torch.arange(len(chunk), device=device) * k
        return F.cross_entropy(logits, target), k

    @torch.no_grad()
    def evaluate(n: int = 800) -> tuple[float, float, int]:
        model.eval()
        chunk = hold[:n]
        picks = gold_first = 0
        for r in chunk:
            texts = [r["gold"]] + r["cands"]
            iv = F.normalize(model.image_vec(image_batch([r])), dim=-1)
            tv = F.normalize(model.text_vec(encode(texts), pad), dim=-1)
            s = (iv @ tv.T).squeeze(0)
            picks += int(s.argmax().item() == 0)
            gold_first += int(s[0] >= s[1:].max())
        return picks / len(chunk), gold_first / len(chunk), len(chunk)

    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        random.shuffle(train)
        run, seen = 0.0, 0
        for i in range(steps):
            chunk = train[i * args.batch : (i + 1) * args.batch]
            if len(chunk) < 2:
                continue
            loss, _ = step_loss(chunk)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run += float(loss)
            seen += 1
            if seen % 100 == 0:
                print(f"  e{ep + 1} {i + 1}/{steps} loss {run / 100:.4f} ({(time.time() - t0):.0f}s)",
                      flush=True)
                run = 0.0
        acc, rank1, n = evaluate()
        print(f"epoch {ep + 1}: holdout picks gold {acc:.3f} (rank-1 would be {rank1:.3f}) n={n} "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"model_state_dict": model.state_dict(),
                    "args": {"gen": args.gen, "vocab": args.vocab, "image_size": args.image_size}},
                   args.out)
        print(f"  -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
