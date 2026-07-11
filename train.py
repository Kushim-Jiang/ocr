#!/usr/bin/env python3
"""Train the IDS OCR model.  Supports incremental training from checkpoints.

Usage
-----
    # Train from scratch
    python train.py --data-root data/train --epochs 100

    # Resume from checkpoint
    python train.py --data-root data/train --resume checkpoints/ids_ocr_baseline_best.pt --epochs 50

    # Incremental: load model, train more on new data
    python train.py --data-root data/train_v2 --resume checkpoints/ids_ocr_baseline_best.pt --epochs 30 --lr 1e-4
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch


def main():
    import argparse
    import json
    import threading
    from http.server import HTTPServer
    from tools.dashboard import Handler, HOST, PORT
    from model.config import TrainConfig
    from model.tokenizer import IDSTokenizer
    from model.dataset import IDSImageDataset
    from model.model import IDSOCRModel

    # Start dashboard in background thread
    server = HTTPServer((HOST, PORT), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"📊 Dashboard: http://{HOST}:{PORT}")
    from model.train import train_one_epoch, warmup_cosine
    from model.semantic_loss import SemanticLoss
    from torch import optim
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description="Train IDS OCR model")
    parser.add_argument("--data-root", default="data/train")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--run-name", default="ids_ocr_baseline", help="Run / checkpoint name prefix")
    parser.add_argument("--resume", default=None, help="Path to checkpoint .pt file to resume from")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--enc-depth", type=int, default=6)
    parser.add_argument("--dec-depth", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--ids-path", default="ids/ids_lv0.txt", help="Path to lv0 IDS file for vocabulary")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    cfg = TrainConfig(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        embed_dim=args.embed_dim,
        save_dir=args.save_dir,
        image_size=args.image_size,
        max_seq_len=args.max_seq_len,
        enc_depth=args.enc_depth,
        dec_depth=args.dec_depth,
        num_heads=args.num_heads,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        run_name=args.run_name,
    )
    print(f"Config: {cfg}")

    # ── Tokenizer ──
    vocab_path = Path(args.data_root) / "vocab.txt"
    global_vocab = Path("data/vocab.txt")
    if vocab_path.exists():
        tokenizer = IDSTokenizer.load_vocab(vocab_path)
    elif global_vocab.exists():
        tokenizer = IDSTokenizer.load_vocab(global_vocab)
        print(f"Using global vocab from {global_vocab}")
    else:
        # Build vocab from lv0 IDS data — keep only ASCII alphanumeric codes
        ids_path = getattr(args, "ids_path", "ids/ids_lv0.txt")
        from idsparser.parser import load_ids, _node_to_tree_str

        db = load_ids(ids_path)
        primitives: set[str] = set()
        for key in db._data:
            for tree in db.resolve(key):
                s = _node_to_tree_str(tree)
                i = 0
                while i < len(s):
                    if s[i] == "#":
                        j = s.index(")", i) + 1
                        content = s[i + 2 : j - 1]
                        if all(c.isascii() and c.isalnum() for c in content):
                            primitives.add(s[i:j])
                        i = j
                    else:
                        i += 1
        tokenizer = IDSTokenizer(primitives)
        tokenizer.save_vocab(vocab_path)
        print(f"Vocabulary saved ({len(primitives)} primitives)")

    # ── Data ──
    full_ds = IDSImageDataset(args.data_root, tokenizer, args.image_size, args.max_seq_len)
    n = len(full_ds)
    train_n = int(n * cfg.train_ratio)
    val_n = int(n * cfg.val_ratio)

    train_ds = IDSImageDataset(args.data_root, tokenizer, args.image_size, args.max_seq_len, augment=True)
    val_ds = IDSImageDataset(args.data_root, tokenizer, args.image_size, args.max_seq_len, augment=False)
    train_ds.samples = full_ds.samples[:train_n]
    val_ds.samples = full_ds.samples[train_n : train_n + val_n]

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Model ──
    model = IDSOCRModel(
        vocab_size=tokenizer.vocab_size,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        pad_id=tokenizer.pad_id,
        img_size=args.image_size,
        embed_dim=args.embed_dim,
        enc_depth=args.enc_depth,
        dec_depth=args.dec_depth,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
    ).to(device)

    start_epoch = 1
    best_val_loss = float("inf")
    ckpt = None

    # ── Resume from checkpoint (incremental training) ──
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"]
        # Handle vocab size mismatch: keep old params where shapes match,
        # keep randomly initialized for new tokens
        own_state = model.state_dict()
        for name, param in state.items():
            if name in own_state and param.shape == own_state[name].shape:
                own_state[name].copy_(param)
        model.load_state_dict(own_state)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"Resumed from {args.resume} (epoch {start_epoch - 1}, val_loss={best_val_loss:.4f})")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # ── Optimizer ──
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if args.resume and ckpt is not None and "optimizer_state_dict" in ckpt:
        ckpt_cfg = ckpt.get("config")
        old_vocab = getattr(ckpt_cfg, "vocab_size", 0) if ckpt_cfg is not None else 0
        if old_vocab == tokenizer.vocab_size:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        else:
            print(f"  (optimizer state skipped — vocab {old_vocab}->{tokenizer.vocab_size})")

    total_steps = cfg.epochs * len(train_loader)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(1.0, step, cfg.warmup_steps, total_steps)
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

    # ── Train loop ──
    global_step = 0
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, start_epoch + cfg.epochs):
        print(f"\n--- Epoch {epoch}/{start_epoch + cfg.epochs - 1} ---")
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
        print(f"  Val loss: {val_loss:.4f}")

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
            print(f"  Saved checkpoint -> {ckpt_path}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
