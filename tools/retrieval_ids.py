"""Retrieval-based recognition: one global comparison instead of a token chain.

Why this shape of model:

* Generation compounds errors.  Predicting an IDS string token by token gives
  accuracy p^n (p = per-leaf accuracy, n = leaves), which is why the
  component pipeline saturates: 0.92^7.5 ~ 0.53.  Retrieval compares the image
  with every candidate *once*, so there is no compounding.
* Checked first: all 4,298 Ext J characters have a unique IDS string, so
  picking the right IDS is equivalent to picking the right character — the
  retrieval ceiling is 1.0000.
* The zero-shot CCR literature (RAN, STAR, RSST, Hi-GITA, the 2026
  global-to-local work) all report over a *given* unseen-class list, so
  scoring against the Ext J inventory is the standard protocol, not a shortcut.

Usage::

    python -m tools.retrieval_ids --epochs 20
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer

EXTJ = (0x323B0, 0x3347F)


def is_extj(ch: str) -> bool:
    return EXTJ[0] <= ord(ch[0]) <= EXTJ[1]


def build_index(root: Path, labels: str, size: int, cache: Path, max_images: int = 0):
    """Memmap of glyph images + per-image character index + per-character IDS."""
    meta_p = cache.with_suffix(".json")
    if meta_p.exists() and cache.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        arr = np.load(cache, mmap_mode="r")
        return arr, np.array(meta["char_idx"], dtype=np.int32), meta

    from PIL import Image
    from tqdm import tqdm

    rows = [json.loads(ln) for ln in (root / labels).read_text(encoding="utf-8").splitlines() if ln]
    rows = [e for e in rows if e.get("ids") and e.get("composed")]
    if max_images:
        random.Random(0).shuffle(rows)
        rows = rows[:max_images]

    chars: dict[str, int] = {}
    char_ids: list[str] = []
    char_str: list[str] = []
    char_idx: list[int] = []
    files: list[str] = []
    for e in rows:
        ch = e["composed"]
        if ch not in chars:
            chars[ch] = len(char_ids)
            char_ids.append(ch)
            char_str.append(e["ids"])
        char_idx.append(chars[ch])
        files.append(e["file"])

    n = len(files)
    arr = np.lib.format.open_memmap(cache, mode="w+", dtype=np.uint8, shape=(n, size, size))
    img_dir = root / "images"
    for i, f in enumerate(tqdm(files, desc="images", leave=False)):
        img = Image.open(img_dir / f).convert("L").resize((size, size), Image.BILINEAR)
        arr[i] = np.asarray(img, dtype=np.uint8)
    arr.flush()
    meta = {"chars": char_ids, "ids": char_str, "char_idx": char_idx, "size": size, "n": n}
    meta_p.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return arr, np.array(char_idx, dtype=np.int32), meta


class GlyphSet(Dataset):
    def __init__(self, arr, char_idx, size: int):
        self.arr = arr
        self.char_idx = char_idx
        self.size = size

    def __len__(self) -> int:
        return len(self.char_idx)

    def __getitem__(self, i):
        a = torch.from_numpy(np.ascontiguousarray(self.arr[i])).float().unsqueeze(0)
        return a, int(self.char_idx[i])


class ImgEncoder(nn.Module):
    def __init__(self, out_dim: int = 256, width: int = 32, depth: int = 5):
        super().__init__()

        blocks = []
        cin = 1
        ch = width
        for _ in range(depth):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(cin, ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(ch),
                    nn.GELU(),
                    nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(ch),
                    nn.GELU(),
                    nn.MaxPool2d(2),
                )
            )
            cin = ch
            ch = min(512, ch * 2)
        self.net = nn.Sequential(*blocks)
        self.proj = nn.Linear(cin, out_dim)

    def forward(self, x):
        x = self.net(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return F.normalize(self.proj(x), dim=-1)


class TextEncoder(nn.Module):
    """Pooled IDS encoder: multiset of units/operators + sequence endpoints.

    Deliberately cheap: thousands of negative IDS strings are encoded per step,
    so a transformer over the full sequence dominated the runtime (9.6 s/step).
    Mean/max pooling keeps the information that matters for retrieval — which
    components occur and which operators — while staying ~50x cheaper.
    """

    def __init__(self, vocab: int, out_dim: int = 256, dim: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 3, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, out_dim),
        )

    def forward(self, ids, mask):
        h = self.embed(ids)
        m = mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        neg = h.masked_fill(~mask.unsqueeze(-1), -1e4)
        mx = neg.max(1).values
        # last real token position carries the closing structure
        lengths = mask.sum(1).clamp(min=1) - 1
        last = h[torch.arange(h.shape[0], device=h.device), lengths]
        return F.normalize(self.mlp(torch.cat([mean, mx, last], dim=1)), dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_codecharts")
    ap.add_argument("--train-labels", default="labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--cache", default="temp/retr")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--max-seq", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temp", type=float, default=0.07)
    ap.add_argument("--extra-neg", type=int, default=4096, help="Extra text-only negatives per step")
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/retrieval.pt")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cache = Path(args.cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)

    train_arr, train_ci, train_meta = build_index(
        root, args.train_labels, args.size, cache / f"train_{args.size}.npy", args.max_images
    )
    ho_arr, ho_ci, ho_meta = build_index(root, args.holdout_labels, args.size, cache / f"extj_{args.size}.npy")
    print(f"train images {len(train_ci)}  chars {len(train_meta['chars'])}")
    print(f"extj  images {len(ho_ci)}  chars {len(ho_meta['chars'])}")

    # tokenizer over every IDS string that can appear
    all_ids = list(train_meta["ids"]) + list(ho_meta["ids"])
    tok = IDSTokenizer.from_labels(all_ids)
    print(f"vocab {tok.vocab_size}")

    def encode_ids(strings: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.zeros((len(strings), args.max_seq), dtype=torch.long)
        msk = torch.zeros((len(strings), args.max_seq), dtype=torch.bool)
        unk = tok._token_to_id["<UNK>"]
        for i, s in enumerate(strings):
            toks = tok.tokenize(s)[: args.max_seq - 2]
            ids = [tok.bos_id] + [tok._token_to_id.get(t, unk) for t in toks] + [tok.eos_id]
            out[i, : len(ids)] = torch.tensor(ids)
            msk[i, : len(ids)] = True
        return out, msk

    train_text, train_tmask = encode_ids(train_meta["ids"])
    ho_text, ho_tmask = encode_ids(ho_meta["ids"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    img_enc = ImgEncoder(args.dim, width=args.width, depth=args.depth).to(device)
    txt_enc = TextEncoder(tok.vocab_size, args.dim).to(device)
    params = list(img_enc.parameters()) + list(txt_enc.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(train_ci) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps))

    loader = DataLoader(
        GlyphSet(train_arr, train_ci, args.size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    train_text = train_text.to(device)
    train_tmask = train_tmask.to(device)

    for epoch in range(1, args.epochs + 1):
        img_enc.train()
        txt_enc.train()
        t0 = time.time()
        total = correct = 0
        run = 0.0
        n_extra = args.extra_neg
        for i, (x, ci) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            ci = ci.to(device, non_blocking=True)
            zi = img_enc(x)
            zt = txt_enc(train_text[ci], train_tmask[ci])
            # Extra text-only negatives: in-batch negatives alone number only
            # `batch_size`, while inference discriminates among ~4.3k candidates.
            # The text encoder is cheap, so add many more negatives here.
            if n_extra:
                extra = torch.randint(0, train_text.shape[0], (n_extra,), device=device)
                zt_all = torch.cat([zt, txt_enc(train_text[extra], train_tmask[extra])], dim=0)
            else:
                zt_all = zt
            logits = zi @ zt_all.t() / args.temp
            target = torch.arange(len(ci), device=device)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * len(ci)
            total += len(ci)
            correct += (logits.argmax(1) == target).sum().item()
            if (i + 1) % 50 == 0:
                print(f"  e{epoch} {i+1} loss {run/total:.4f} batch-acc {correct/total:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        print(f"epoch {epoch}: loss {run/total:.4f} batch-acc {correct/total:.4f} ({time.time()-t0:.0f}s)", flush=True)

        if epoch % 4 == 0 or epoch == args.epochs:
            img_enc.eval()
            txt_enc.eval()
            with torch.no_grad():
                zt_ho = txt_enc(ho_text.to(device), ho_tmask.to(device))
                imgs = []
                for s in range(0, len(ho_ci), 512):
                    xb = torch.from_numpy(np.ascontiguousarray(ho_arr[s : s + 512])).float().to(device)
                    imgs.append(img_enc(xb.unsqueeze(1)))
                zi_ho = torch.cat(imgs)
                sim = zi_ho @ zt_ho.t()
                truth = torch.from_numpy(ho_ci).to(device)
                topk = sim.topk(10, dim=1).indices
                acc = [(topk[:, :k] == truth[:, None]).any(1).float().mean().item() for k in (1, 5, 10)]
            print(f"  >> ExtJ retrieval top-1 {acc[0]:.4f}  top-5 {acc[1]:.4f}  top-10 {acc[2]:.4f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"img": img_enc.state_dict(), "txt": txt_enc.state_dict(), "vocab": tok._token_to_id, "dim": args.dim},
        args.out,
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
