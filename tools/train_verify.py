"""A verifier that scores how well an IDS string describes an image.

The generator's top-1 is 0.9319 `vs_char` while its beam-4 pool holds an equivalent
answer for 0.9607 of rows, so a third of the remaining error is *ranking*, not
knowledge.  Earlier selector heuristics (agreement voting, length, clustering) all
lost to rank-1, and the 5.19 validator capped at 0.865 `either`; this is the other
choice: learn a scorer.

It is deliberately a small model: the image side is the frozen encoder of the
generator (the same 196-token memory the decoder sees), and the label side is a
2-layer transformer over tokens plus a pooled dot product.  Training is contrastive
with in-batch negatives (one image against 63 labels, one label against 63 images),
so it costs one encoder pass per epoch and no text generation.

    python -m tools.train_verify --epochs 4 --batch 64 --out temp/gen/verifier.pt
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
from tools.train_gen import is_extj  # noqa: E402

ROOT = Path("data_hi")


def load_rows(limit: int = 0, seed: int = 0) -> list[dict]:
    rows = []
    for line in (ROOT / "labels_c150.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        if is_extj(r.get("file", "")):
            continue
        rows.append(r)
        if limit and len(rows) >= limit:
            break
    random.Random(seed).shuffle(rows)
    return rows


def to_tensor(im: Image.Image, side: int) -> torch.Tensor:
    a = np.asarray(im.convert("L").resize((side, side), Image.BILINEAR), dtype=np.float32)
    return torch.from_numpy(a / 127.5 - 1.0)[None]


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
    def __init__(self, encoder: nn.Module, tok: IDSTokenizer, dim: int = 256):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.text = LabelEncoder(tok.vocab_size, dim=dim)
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
    ap.add_argument("--init", default="temp/gen/vitprim2_best.pt")
    ap.add_argument("--vocab", default="temp/gen/s1_vocab_prim.txt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rows", type=int, default=0, help="0 = every non-Ext-J chart row")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--holdout", type=int, default=2000, help="rows kept out to report accuracy")
    ap.add_argument("--out", default="temp/gen/verifier.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = IDSTokenizer.load_vocab(Path(args.vocab))
    ck = torch.load(args.init, map_location=device, weights_only=False)
    gen = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                      pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    gen.load_state_dict(ck["model_state_dict"])

    rows = load_rows(args.rows, args.seed)
    hold = rows[: args.holdout]
    train = rows[args.holdout:]
    print(f"rows: {len(train)} train, {len(hold)} holdout", flush=True)

    model = Verifier(gen.encoder, tok).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=0.01)
    steps = max(1, len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps * args.epochs,
                                                pct_start=0.1)
    pad = tok.pad_id

    def batch_tensors(chunk: list[dict]):
        xb = torch.stack([to_tensor(Image.open(ROOT / "images" / r["file"]), args.image_size)
                          for r in chunk]).to(device)
        ids = [tok.encode(r["ids"], max_len=96) for r in chunk]
        width = max(len(s) for s in ids)
        lb = torch.full((len(ids), width), pad, dtype=torch.long)
        for i, s in enumerate(ids):
            lb[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return xb, lb.to(device)

    @torch.no_grad()
    def evaluate(n: int = 400) -> tuple[float, float]:
        model.eval()
        chunk = hold[:n]
        xb, lb = batch_tensors(chunk)
        logits = model.logit_scale.exp() * model.image_vec(xb) @ model.text_vec(lb, pad).T
        top1 = (logits.argmax(1) == torch.arange(len(chunk), device=device)).float().mean().item()
        # A 4-way choice is the real job: is the right label preferred over three others?
        idx = torch.stack([torch.randperm(len(chunk), device=device)[:4] for _ in range(len(chunk))])
        idx[:, 0] = torch.arange(len(chunk), device=device)
        four = logits.gather(1, idx)
        pick4 = (four.argmax(1) == 0).float().mean().item()
        return top1, pick4

    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        random.shuffle(train)
        run = 0.0
        for i in range(steps):
            chunk = train[i * args.batch : (i + 1) * args.batch]
            if len(chunk) < 4:
                continue
            xb, lb = batch_tensors(chunk)
            iv = F.normalize(model.image_vec(xb), dim=-1)
            tv = F.normalize(model.text_vec(lb, pad), dim=-1)
            logits = model.logit_scale.exp() * iv @ tv.T
            target = torch.arange(len(chunk), device=device)
            loss = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss)
            if (i + 1) % 200 == 0:
                print(f"  e{ep + 1} {i + 1}/{steps} loss {run / 200:.4f} ({(time.time() - t0):.0f}s)",
                      flush=True)
                run = 0.0
        top1, pick4 = evaluate()
        print(f"epoch {ep + 1}: holdout retrieval top1 {top1:.3f}  pick-1-of-4 {pick4:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"model_state_dict": model.state_dict(),
                    "args": {"init": args.init, "vocab": args.vocab,
                             "image_size": args.image_size}}, args.out)
        print(f"  -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
