"""
Default configuration for training the IDS OCR model.

All values can be overridden via command-line arguments or YAML.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    # Data
    data_root: str = "./data_codecharts"  # root dir with images + labels
    image_size: int = 128
    max_seq_len: int = 128
    train_ratio: float = 0.9
    val_ratio: float = 0.05
    resume: str = ""
    labels_file: str = "labels.jsonl"
    max_train_samples: int = 0  # 0 = use everything (quick experiments)
    max_val_samples: int = 0

    # Model architecture
    embed_dim: int = 256
    enc_depth: int = 6
    dec_depth: int = 6
    num_heads: int = 8
    dropout: float = 0.1

    # Training
    batch_size: int = 64
    epochs: int = 100
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    loss_mode: str = "ce"  # "ce" | "similarity" (legacy)
    seed: int = 42
    num_workers: int = 4

    # Logging / saving
    log_interval: int = 50
    eval_interval: int = 500
    save_dir: str = "./checkpoints"
    run_name: str = "ids_ocr_baseline"
    vocab_path: str = ""  # empty → <data_root>/vocab.txt (rebuilt from labels)

    # Generation
    gen_max_len: int = 64
