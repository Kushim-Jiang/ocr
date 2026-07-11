"""
Training loop for the IDS OCR model.

Usage::

    python -m model.train --data-root ./data --epochs 100
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure the repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.config import TrainConfig
from model.tokenizer import IDSTokenizer
from model.dataset import IDSImageDataset
from model.model import IDSOCRModel
from model.semantic_loss import SemanticLoss
from tools.dashboard import TrainingLogger

_logger = TrainingLogger()

# ── Helpers ─────────────────────────────────────────────────────────────


class TreeWeightedLoss(nn.Module):
    """Cross-entropy with tree-structure weighting.

    Operator tokens (⿰⿱… defining tree structure) get higher weight
    than primitive tokens (#(H)…).  PAD tokens are ignored.
    """

    def __init__(self, ignore_index: int = -100, operator_weight: float = 2.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.operator_weight = operator_weight
        self._op_cps = {
            0x2FF0,
            0x2FF1,
            0x2FF2,
            0x2FF3,
            0x2FF4,
            0x2FF5,
            0x2FF6,
            0x2FF7,
            0x2FF8,
            0x2FF9,
            0x2FFA,
            0x2FFB,
            0x2FFC,
            0x2FFD,
            0x2FFE,
            0x2FFF,
            ord("["),
            ord("]"),
            ord("-"),
        }

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(-1, V), target.reshape(-1), reduction="none")
        loss = loss.view(B, T)

        # Weight by token type: operators get higher weight
        weights = torch.ones_like(loss)
        for op_cp in self._op_cps:
            weights[target == ord(chr(op_cp))] = self.operator_weight

        # Mask out PAD positions
        mask = target != self.ignore_index
        loss = (loss * weights * mask).sum() / (mask * weights).sum().clamp(min=1)
        return loss


class LabelSmoothing(nn.Module):
    """Cross-entropy with label smoothing."""

    def __init__(self, smoothing: float = 0.1, ignore_index: int = -100):
        super().__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        V = logits.size(-1)
        log_probs = logits.log_softmax(dim=-1)
        smoothed = torch.full_like(log_probs, self.smoothing / (V - 1))
        smoothed.scatter_(-1, target.unsqueeze(-1), 1.0 - self.smoothing)
        loss = -(smoothed * log_probs).sum(dim=-1)
        mask = target != self.ignore_index
        return loss[mask].mean()


def warmup_cosine(lr: float, step: int, warmup: int, total: int) -> float:
    """Cosine LR schedule with linear warmup."""
    if step < warmup:
        return lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ── Training ─────────────────────────────────────────────────────────────


def train_one_epoch(
    model: IDSOCRModel,
    loader: DataLoader,
    val_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    scheduler,
    cfg: TrainConfig,
    epoch: int,
    global_step: int,
    device: torch.device,
) -> tuple[int, float]:
    model.train()
    total_loss = 0.0
    n_batches = 0
    start = time.time()
    pbar = tqdm(loader, desc=f"Epoch {epoch} train", leave=False)

    log_epoch_done = False

    for images, tokens in pbar:
        images = images.to(device)  # (B, 1, H, W)
        tokens = tokens.to(device)  # (B, T)  w/ BOS … EOS … PAD

        # Shift right: decoder input  = tokens[:, :-1]
        #               target        = tokens[:, 1:]
        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]

        logits = model(images, inp)  # (B, T-1, V)
        loss = criterion(logits, tgt)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1
        global_step += 1

        # Update progress bar
        lr_now = optimizer.param_groups[0]["lr"]
        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr_now:.2e}")

        # Log every step
        _logger.log(
            step=global_step,
            epoch=epoch,
            loss=round(loss.item(), 6),
            lr=lr_now,
        )

        if global_step % cfg.eval_interval == 0:
            val_loss = evaluate(model, val_loader, criterion, device)
            tqdm.write(f"  >>> step {global_step}: eval loss {val_loss:.4f}")
            # Also bump epoch in log so dashboard picks it up
            if not log_epoch_done:
                _logger.log(step=global_step, epoch=epoch)
                log_epoch_done = True
            model.train()

    avg_loss = total_loss / max(1, n_batches)
    tqdm.write(f"  Epoch {epoch} avg loss {avg_loss:.4f}  ({time.time()-start:.1f}s)")
    # Evaluate at epoch end
    val_loss = evaluate(model, val_loader, criterion, device)
    _logger.log(step=global_step, epoch=epoch, val_loss=round(val_loss, 6))
    return global_step, val_loss


@torch.no_grad()
def evaluate(
    model: IDSOCRModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    pbar = tqdm(loader, desc="  Evaluating", leave=False)
    for images, tokens in pbar:
        images = images.to(device)
        tokens = tokens.to(device)
        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]
        logits = model(images, inp)
        loss = criterion(logits, tgt)
        total_loss += loss.item()
        n += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / max(1, n)


# ── Main ────────────────────────────────────────────────────────────────


def main(cfg: TrainConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: {cfg}")

    # ── Tokenizer ───────────────────────────────────────────────────
    import json

    vocab_path = Path(cfg.data_root) / "vocab.txt"
    if vocab_path.exists():
        tokenizer = IDSTokenizer.load_vocab(vocab_path)
    else:
        # Build from existing label file
        labels_path = Path(cfg.data_root) / "labels.jsonl"
        raw_lines = [ln for ln in labels_path.read_text(encoding="utf-8").strip().splitlines() if ln]
        primitives: set[str] = set()
        for line in tqdm(raw_lines, desc="Building vocab"):
            entry = json.loads(line)
            s = entry["ids"]
            i = 0
            while i < len(s):
                if s[i] == "#":
                    j = s.index(")", i) + 1
                    primitives.add(s[i:j])
                    i = j
                elif 0x2FF0 <= ord(s[i]) <= 0x2FFF:
                    i += 1
                else:
                    i += 1
        tokenizer = IDSTokenizer(primitives)
        tokenizer.save_vocab(vocab_path)
        print(f"Vocabulary saved ({len(primitives)} primitives)")

    print(f"Vocab size: {tokenizer.vocab_size}")

    # ── Data ────────────────────────────────────────────────────────
    full_ds = IDSImageDataset(cfg.data_root, tokenizer, cfg.image_size, cfg.max_seq_len)
    n = len(full_ds)
    train_n = int(n * cfg.train_ratio)
    val_n = int(n * cfg.val_ratio)

    train_ds = IDSImageDataset(cfg.data_root, tokenizer, cfg.image_size, cfg.max_seq_len, augment=True)
    val_ds = IDSImageDataset(cfg.data_root, tokenizer, cfg.image_size, cfg.max_seq_len, augment=False)
    train_ds.samples = full_ds.samples[:train_n]
    val_ds.samples = full_ds.samples[train_n : train_n + val_n]

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Model ───────────────────────────────────────────────────────
    model = IDSOCRModel(
        vocab_size=tokenizer.vocab_size,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        pad_id=tokenizer.pad_id,
        img_size=cfg.image_size,
        embed_dim=cfg.embed_dim,
        enc_depth=cfg.enc_depth,
        dec_depth=cfg.dec_depth,
        num_heads=cfg.num_heads,
        max_seq_len=cfg.max_seq_len,
        dropout=cfg.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # ── Optimiser ───────────────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    total_steps = cfg.epochs * len(train_loader)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: warmup_cosine(1.0, step, cfg.warmup_steps, total_steps),
    )

    ignore_idx = tokenizer.pad_id
    # Structural loss: penalise illegal IDS, reward equivalent forms.
    criterion = SemanticLoss(
        tokenizer,
        ignore_index=ignore_idx,
        operator_weight=2.0,
        illegal_penalty=100.0,
        use_equivalence=True,
        label_smoothing=cfg.label_smoothing,
    )

    # ── Train loop ──────────────────────────────────────────────────
    global_step = 0
    best_val_loss = float("inf")
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    epoch_pbar = tqdm(range(1, cfg.epochs + 1), desc="Training")
    for epoch in epoch_pbar:
        epoch_pbar.set_description(f"Epoch {epoch}/{cfg.epochs}")
        global_step, val_loss = train_one_epoch(
            model,
            train_loader,
            val_loader,
            optimizer,
            criterion,
            scheduler,
            cfg,
            epoch,
            global_step,
            device,
        )

        epoch_pbar.set_postfix(val_loss=f"{val_loss:.4f}")
        tqdm.write(f"  Epoch {epoch}/{cfg.epochs} val loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = save_dir / f"{cfg.run_name}_best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "config": cfg,
                },
                ckpt_path,
            )
            print(f"  Saved checkpoint to {ckpt_path}")

    print("\nTraining complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--save-dir", default="./checkpoints")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint .pt file (incremental training)")
    args = parser.parse_args()

    cfg = TrainConfig(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        embed_dim=args.embed_dim,
        save_dir=args.save_dir,
    )
    main(cfg)
