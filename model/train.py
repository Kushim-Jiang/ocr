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
from model.tokenizer import IDSTokenizer, UNK
from model.dataset import IDSImageDataset
from model.model import IDSOCRModel
from model.semantic_loss import TreeSimilarityLoss
from idsparser.parser import _tree_similarity, parse_node, IDSParseError
from tools.dashboard import TrainingLogger

_logger = TrainingLogger()

# ── Helpers ─────────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    """Seed every RNG used by training so runs are reproducible."""
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    tokenizer=None,
) -> tuple[int, float, float]:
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

        # Log periodically (cfg.log_interval is in steps; 0 disables)
        if cfg.log_interval and global_step % cfg.log_interval == 0:
            _logger.log(
                step=global_step,
                epoch=epoch,
                loss=round(loss.item(), 6),
                lr=lr_now,
            )

        if global_step % cfg.eval_interval == 0:
            val_loss, val_ce, _ = evaluate(model, val_loader, criterion, device)
            tqdm.write(f"  >>> step {global_step}: eval loss {val_loss:.4f} ce {val_ce:.4f}")
            if not log_epoch_done:
                _logger.log(step=global_step, epoch=epoch)
                log_epoch_done = True
            model.train()

    avg_loss = total_loss / max(1, n_batches)
    tqdm.write(f"  Epoch {epoch} avg loss {avg_loss:.4f}  ({time.time()-start:.1f}s)")
    # Evaluate at epoch end — collect predictions for dashboard
    val_loss, val_ce, predictions = evaluate(
        model, val_loader, criterion, device, tokenizer=tokenizer, max_gen_len=cfg.gen_max_len
    )
    log_data: dict = {
        "step": global_step,
        "epoch": epoch,
        "val_loss": round(val_loss, 6),
        "val_ce": round(val_ce, 6),
    }
    if predictions:
        avg_sim = sum(p["sim"] for p in predictions) / len(predictions)
        log_data["avg_sim"] = round(avg_sim, 4)
        log_data["predictions"] = predictions
    _logger.log(**log_data)
    return global_step, val_loss, val_ce


@torch.no_grad()
def evaluate(
    model: IDSOCRModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    tokenizer=None,
    max_gen_len: int = 64,
) -> tuple[float, float, list[dict] | None]:
    """Evaluate and optionally return per-sample predictions for the dashboard.

    Returns ``(loss, ce, predictions | None)``. ``loss`` is the training
    objective (includes the invalid-IDS penalty and similarity scaling) and
    is *not* comparable across vocabularies; ``ce`` is plain teacher-forced
    cross-entropy and is.
    """
    model.eval()
    total_loss = 0.0
    total_ce = 0.0
    n = 0
    predictions: list[dict] | None = [] if tokenizer else None
    pbar = tqdm(loader, desc="  Evaluating", leave=False)

    for batch_idx, (images, tokens) in enumerate(pbar):
        images = images.to(device)
        tokens = tokens.to(device)
        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]
        logits = model(images, inp)
        loss = criterion(logits, tgt)
        total_loss += loss.item()
        # Plain per-token CE (no similarity scaling / invalid penalty) so the
        # number stays comparable across vocabularies and runs.
        total_ce += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=model.pad_id,
        ).item()
        n += 1

        # Collect predictions from the first batch only (for dashboard)
        if predictions is not None and batch_idx == 0:
            # Greedy full-sequence generation for display
            generated = model.generate(images, max_len=max_gen_len)  # (B, L)
            for i in range(min(images.size(0), 8)):
                pred_str = tokenizer.decode(generated[i].tolist(), strip_special=True)
                tgt_str = tokenizer.decode(tokens[i].tolist(), strip_special=True)
                # Compute tree similarity
                try:
                    na = parse_node(pred_str)
                    nb = parse_node(tgt_str)
                    sim = _tree_similarity(na, nb)
                except IDSParseError:
                    sim = 0.0
                predictions.append(
                    {
                        "file": loader.dataset.samples[batch_idx * loader.batch_size + i]["file"],
                        "pred": pred_str,
                        "target": tgt_str,
                        "sim": round(sim, 4),
                    }
                )

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(1, n)
    avg_ce = total_ce / max(1, n)
    return avg_loss, avg_ce, predictions


# ── Main ────────────────────────────────────────────────────────────────


def main(cfg: TrainConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    print(f"Device: {device}")
    print(f"Config: {cfg}")

    # ── Tokenizer ───────────────────────────────────────────────────
    import json

    from model.dataset import load_label_entries, split_samples

    vocab_path = Path(
        cfg.vocab_path
        or Path(cfg.data_root)
        / ("vocab.txt" if cfg.labels_file == "labels.jsonl" else f"vocab_{Path(cfg.labels_file).stem}.txt")
    )
    samples = load_label_entries(cfg.data_root, cfg.labels_file)
    if not samples:
        raise SystemExit(f"no labelled samples found under {cfg.data_root}")

    if cfg.vocab_path and vocab_path.exists():
        tokenizer = IDSTokenizer.load_vocab(vocab_path)
        print(f"Loaded vocabulary from {vocab_path}")
    else:
        # Always rebuild from the current labels: a stale vocab silently
        # truncates labels to <UNK>, which is impossible to notice afterwards.
        ids_strings = (e["ids"] for e in samples)
        tokenizer = IDSTokenizer.from_labels(ids_strings)
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save_vocab(vocab_path)
        print(f"Vocabulary saved ({len(tokenizer._primitives)} primitives, {len(tokenizer._components)} components) -> {vocab_path}")
        # Reload so training and inference share an identical token→id map.
        tokenizer = IDSTokenizer.load_vocab(vocab_path)

    unk = tokenizer._token_to_id[UNK]
    missing = sum(1 for e in samples if unk in tokenizer.encode(e["ids"], max_len=cfg.max_seq_len))
    if missing:
        raise SystemExit(
            f"{missing} labels contain tokens missing from the vocabulary — "
            "delete the vocab file or pass --vocab explicitly"
        )
    truncated = sum(
        1
        for e in samples
        if len(tokenizer.tokenize(e["ids"])) + 2 > cfg.max_seq_len
    )
    if truncated:
        print(f"WARNING: {truncated} labels exceed max_seq_len={cfg.max_seq_len} and will be truncated")

    print(f"Vocab size: {tokenizer.vocab_size}")

    # ── Data ────────────────────────────────────────────────────────
    train_samples, val_samples, _ = split_samples(
        samples, cfg.train_ratio, cfg.val_ratio, cfg.seed
    )
    if cfg.max_train_samples:
        train_samples = train_samples[: cfg.max_train_samples]
    if cfg.max_val_samples:
        val_samples = val_samples[: cfg.max_val_samples]
    train_ds = IDSImageDataset(
        cfg.data_root, tokenizer, cfg.image_size, cfg.max_seq_len, augment=True, samples=train_samples
    )
    # Validation always uses the single canonical target: sampling a random
    # equivalent during evaluation would make val loss non-comparable.
    val_samples = [{k: v for k, v in s.items() if k != "targets"} for s in val_samples]
    val_ds = IDSImageDataset(
        cfg.data_root, tokenizer, cfg.image_size, cfg.max_seq_len, augment=False, samples=val_samples
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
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
    criterion = TreeSimilarityLoss(
        tokenizer,
        ignore_index=ignore_idx,
        operator_weight=2.0,
        label_smoothing=cfg.label_smoothing,
        mode=cfg.loss_mode,
    )
    print(f"Loss: {cfg.loss_mode}")

    # ── Train loop ──────────────────────────────────────────────────
    global_step = 0
    start_epoch = 1
    best_val_loss = float("inf")
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if cfg.resume:
        resume_path = Path(cfg.resume)
        if not resume_path.exists():
            raise SystemExit(f"checkpoint not found: {resume_path}")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        saved_vocab = state.get("vocab_size")
        if saved_vocab is not None and saved_vocab != tokenizer.vocab_size:
            raise SystemExit(
                f"cannot resume: checkpoint vocab size {saved_vocab} != {tokenizer.vocab_size}"
            )
        model.load_state_dict(state["model_state_dict"])
        if "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = int(state.get("epoch", 0)) + 1
        global_step = int(state.get("global_step", 0))
        best_val_loss = float(state.get("val_loss", float("inf")))
        print(f"Resumed from {resume_path} (epoch {start_epoch - 1}, step {global_step})")

    epoch_pbar = tqdm(range(start_epoch, cfg.epochs + 1), desc="Training")
    for epoch in epoch_pbar:
        epoch_pbar.set_description(f"Epoch {epoch}/{cfg.epochs}")
        global_step, val_loss, val_ce = train_one_epoch(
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
            tokenizer=tokenizer,
        )

        epoch_pbar.set_postfix(val_loss=f"{val_loss:.4f}", val_ce=f"{val_ce:.4f}")
        tqdm.write(f"  Epoch {epoch}/{cfg.epochs} val loss {val_loss:.4f} ce {val_ce:.4f}")

        state = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_loss": val_loss,
            "vocab_size": tokenizer.vocab_size,
            "config": cfg,
        }
        torch.save(state, save_dir / f"{cfg.run_name}_last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = save_dir / f"{cfg.run_name}_best.pt"
            torch.save(state, ckpt_path)
            print(f"  Saved checkpoint to {ckpt_path}")

    print("\nTraining complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data_codecharts")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--enc-depth", type=int, default=6)
    parser.add_argument("--dec-depth", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", default="./checkpoints")
    parser.add_argument("--run-name", default=None, help="Checkpoint name prefix (default ids_ocr_baseline)")
    parser.add_argument("--vocab", default=None, help="Use this vocabulary instead of rebuilding it from the labels")
    parser.add_argument("--labels", default="labels.jsonl", help="Label file inside --data-root")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Cap training samples (0 = all)")
    parser.add_argument("--max-val-samples", type=int, default=0, help="Cap validation samples (0 = all)")
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--loss-mode", default="ce", choices=["ce", "similarity"])
    parser.add_argument("--resume", default=None, help="Resume from checkpoint .pt file (incremental training)")
    args = parser.parse_args()

    cfg = TrainConfig(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        embed_dim=args.embed_dim,
        enc_depth=args.enc_depth,
        dec_depth=args.dec_depth,
        num_heads=args.num_heads,
        dropout=args.dropout,
        image_size=args.image_size,
        max_seq_len=args.max_seq_len,
        num_workers=args.num_workers,
        seed=args.seed,
        save_dir=args.save_dir,
        resume=args.resume or "",
        vocab_path=args.vocab or "",
        labels_file=args.labels,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        eval_interval=args.eval_interval,
        loss_mode=args.loss_mode,
    )
    if args.run_name:
        cfg.run_name = args.run_name
    main(cfg)
