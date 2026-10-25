"""Self-refinement decoder: generate, then repair the sequence with full context.

Why this exists
---------------
Autoregressive decoding compounds: one early token error corrupts everything it
conditions on.  Beam search explores alternatives but is limited by the model's
own left-to-right ranking.

The repair pass attacks the compounding directly and stays purely generative:

  1. decode a sequence (beam search) — the model writes the IDS itself;
  2. re-feed the image together with that sequence, with *masked* positions, and
     let the model re-predict every position using both left and right context;
  3. keep the positions it becomes more confident about, and iterate.

Training therefore needs a model that can fill in a corrupted IDS given the
glyph, i.e. random token replacement/masking during training.  Nothing here
uses a candidate list: every sequence considered is produced by the model.

Usage::

    python -m tools.train_refine --epochs 10
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.encoder import SwinEncoder
from model.tokenizer import IDSTokenizer

EXTJ = (0x323B0, 0x3347F)


def is_extj(ch: str) -> bool:
    return bool(ch) and EXTJ[0] <= ord(ch[0]) <= EXTJ[1]


class RefineDS(Dataset):
    """(image, corrupted IDS) -> clean IDS."""

    def __init__(self, rows, img_dir: Path, tok, size: int, max_len: int,
                 mask_prob: float, train: bool):
        self.rows = rows
        self.img_dir = img_dir
        self.tok = tok
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.train = train
        ops = [c for c in tok._operators] + list(tok._primitives) + list(tok._components)
        self.vocab_pool = torch.tensor([tok._token_to_id[t] for t in ops], dtype=torch.long)
        self.tf = (
            transforms.Compose([
                transforms.RandomAffine(degrees=6, translate=(0.05, 0.05), scale=(0.92, 1.08)),
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ])
            if train
            else transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ])
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        e = self.rows[i]
        img = Image.open(self.img_dir / e["file"]).convert("L")
        clean = self.tok.encode(e["ids"], max_len=self.max_len)
        noisy = list(clean)
        # corrupt the body (never BOS/EOS); PAD stays PAD
        for j in range(1, len(noisy) - 1):
            if noisy[j] == self.tok.pad_id:
                break
            if self.train and random.random() < self.mask_prob:
                noisy[j] = int(self.vocab_pool[random.randrange(len(self.vocab_pool))])
        return self.tf(img), torch.tensor(noisy, dtype=torch.long), torch.tensor(clean, dtype=torch.long)


class Refiner(nn.Module):
    """Bidirectional predictor over IDS tokens, conditioned on the glyph."""

    def __init__(self, vocab: int, embed_dim: int = 192, depth: int = 3, heads: int = 6,
                 max_len: int = 96, dropout: float = 0.1, img_size: int = 96):
        super().__init__()
        self.embed = nn.Embedding(vocab, embed_dim, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)
        self.encoder = SwinEncoder(img_size=img_size, in_chans=1, embed_dim=128, out_dim=embed_dim, drop=dropout)
        layer = nn.TransformerEncoderLayer(embed_dim, heads, embed_dim * 4, dropout=dropout, batch_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab)

    def forward(self, images, tokens):
        # bidirectional self-attention over the (corrupted) IDS
        t = self.embed(tokens) + self.pos[:, : tokens.shape[1], :]
        t = self.blocks(t)
        mem = self.encoder(images)
        # cross-attend every position to the glyph
        return self.head(self.norm(t + _cross_attend(t, mem)))


def _cross_attend(x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
    """Simple single-head cross attention with a residual-safe scale."""
    q = x
    attn = q @ mem.transpose(1, 2) / math.sqrt(q.shape[-1])
    attn = attn.softmax(dim=-1)
    return attn @ mem


@torch.no_grad()
def refine_decode(model, images, seq: torch.Tensor, rounds: int, bos: int, eos: int) -> torch.Tensor:
    """Iteratively rewrite the sequence with full context."""
    cur = seq.clone()
    for _ in range(rounds):
        logits = model(images, cur)
        pred = logits.argmax(dim=-1)
        # keep the BOS/EOS frame stable
        pred[:, 0] = bos
        cur = pred
    return cur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--image-size", type=int, default=96)
    ap.add_argument("--max-seq-len", type=int, default=96)
    ap.add_argument("--embed-dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=120000)
    ap.add_argument("--mask-prob", type=float, default=0.35)
    ap.add_argument("--refine-rounds", type=int, default=5)
    ap.add_argument("--eval-samples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-dir", default="checkpoints")
    ap.add_argument("--run-name", default="refine_v1")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    root = Path(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    rows = [json.loads(ln) for ln in (root / args.labels).read_text(encoding="utf-8").splitlines() if ln]
    train_rows = [e for e in rows if e.get("ids") and e.get("composed") and not is_extj(e["composed"])]
    random.Random(args.seed).shuffle(train_rows)
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    hold_rows = [json.loads(ln) for ln in (root / args.holdout_labels).read_text(encoding="utf-8").splitlines() if ln]
    print(f"train {len(train_rows)}  extj {len(hold_rows)}")

    tok = IDSTokenizer.from_labels(e["ids"] for e in train_rows)
    print(f"vocab {tok.vocab_size}")

    train_ds = RefineDS(train_rows, root / "images", tok, args.image_size, args.max_seq_len, args.mask_prob, True)
    ho_ds = RefineDS(hold_rows[: args.eval_samples], root / "images", tok, args.image_size,
                     args.max_seq_len, 0.0, False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)
    ho_loader = DataLoader(ho_ds, batch_size=max(8, args.batch_size // 2), shuffle=False, num_workers=2)

    model = Refiner(tok.vocab_size, args.embed_dim, args.depth, args.heads,
                    args.max_seq_len, img_size=args.image_size).to(device)
    print(f"params {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * len(train_loader)

    def lr_at(step: int) -> float:
        warm = 500
        if step < warm:
            return step / max(1, warm)
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        nb = 0
        for images, noisy, clean in train_loader:
            images = images.to(device, non_blocking=True)
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            logits = model(images, noisy)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), clean.reshape(-1),
                                   ignore_index=tok.pad_id)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run += loss.item()
            nb += 1
            if nb % 100 == 0:
                print(f"  e{epoch} {nb}/{len(train_loader)} loss {run/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
        print(f"epoch {epoch}: loss {run/max(1,nb):.4f} ({time.time()-t0:.0f}s)", flush=True)

        # Ext J: start from BOS + pads (i.e. no hint at all) and let the
        # refiner build the sequence, then measure after k rounds.
        model.eval()
        for rounds in (1, args.refine_rounds):
            correct = totaln = 0
            with torch.no_grad():
                for images, _noisy, clean in ho_loader:
                    images = images.to(device)
                    clean = clean.to(device)
                    start = torch.full_like(clean, tok.pad_id)
                    start[:, 0] = tok.bos_id
                    out = refine_decode(model, images, start, rounds, tok.bos_id, tok.eos_id)
                    for row, gold in zip(out, clean):
                        pred = tok.decode(row.tolist(), strip_special=True)
                        gt = tok.decode(gold.tolist(), strip_special=True)
                        totaln += 1
                        correct += pred == gt
            print(f"  EXT J char acc (refine x{rounds}) {correct/max(1,totaln):.4f} on {totaln}", flush=True)

        torch.save({"state_dict": model.state_dict(), "vocab_size": tok.vocab_size, "args": vars(args)},
                   Path(args.save_dir) / f"{args.run_name}_last.pt")
    print("done")


if __name__ == "__main__":
    main()
