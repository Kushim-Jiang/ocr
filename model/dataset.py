"""
Dataset and data-loading utilities for the IDS OCR model.

Each sample is a pair (image_tensor, ids_string).

Expected directory structure::

    data_root/
        images/          # *.png / *.jpg grayscale character images
        labels.jsonl     # image filename → lv0 resolved IDS string

Label file format (JSON Lines)::

    {"file": "U+4E2D.png", "ids": "⿱#(D)⿻#(S)#(H)"}
    {"file": "U+4E00.png", "ids": "#(H)"}
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torchvision import transforms
from PIL import Image


class IDSImageDataset(Dataset):
    """Dataset of (character image, resolved IDS string) pairs.

    Parameters
    ----------
    data_root : str | Path
        Directory containing ``images/`` and ``labels.jsonl``.
    image_size : int
        Output size (square), default 64.
    tokenizer : IDSTokenizer
        For encoding IDS strings to token ids.
    max_seq_len : int
        Maximum sequence length for padding.
    augment : bool
        Apply data augmentation (training) or just resizing (eval).
    """

    def __init__(
        self,
        data_root: str | Path,
        tokenizer,
        image_size: int = 128,
        max_seq_len: int = 128,
        augment: bool = False,
    ):
        self.data_root = Path(data_root)
        self.tokenizer = tokenizer
        self.image_size = image_size
        self.max_seq_len = max_seq_len

        # Load labels, keeping only samples with existing images
        labels_path = self.data_root / "labels.jsonl"
        img_dir = self.data_root / "images"
        self.samples: list[dict] = []
        if labels_path.exists():
            lines = [l for l in labels_path.read_text(encoding="utf-8").strip().splitlines() if l]
            for line in tqdm(lines, desc="Loading dataset", leave=False):
                entry = json.loads(line)
                if entry.get("ids") is None:
                    continue
                if (img_dir / entry["file"]).exists():
                    self.samples.append(entry)

        # Transforms
        base = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
        if augment:
            aug = [
                transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                transforms.RandomPerspective(distortion_scale=0.05, p=0.3),
            ]
            self.transform = transforms.Compose(aug + base)
        else:
            self.transform = transforms.Compose(base)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        # Load image
        img_path = self.data_root / "images" / sample["file"]
        img = Image.open(img_path).convert("L")  # grayscale
        image_t: torch.Tensor = self.transform(img)  # type: ignore[assignment]

        # Encode IDS
        ids_str = sample["ids"]
        token_ids = self.tokenizer.encode(ids_str, max_len=self.max_seq_len)
        return image_t, torch.tensor(token_ids, dtype=torch.long)


def create_dataloaders(
    data_root: str | Path,
    tokenizer,
    batch_size: int = 64,
    image_size: int = 128,
    max_seq_len: int = 128,
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    num_workers: int = 4,
):
    """Split the dataset into train/val/test loaders."""
    full = IDSImageDataset(
        data_root,
        tokenizer,
        image_size,
        max_seq_len,
        augment=False,
    )
    n = len(full)
    train_n = int(n * train_ratio)
    val_n = int(n * val_ratio)

    train_set = IDSImageDataset(
        data_root,
        tokenizer,
        image_size,
        max_seq_len,
        augment=True,
    )
    val_set = IDSImageDataset(
        data_root,
        tokenizer,
        image_size,
        max_seq_len,
        augment=False,
    )
    test_set = IDSImageDataset(
        data_root,
        tokenizer,
        image_size,
        max_seq_len,
        augment=False,
    )

    # Reuse the same label list, just split indices
    train_set.samples = full.samples[:train_n]
    val_set.samples = full.samples[train_n : train_n + val_n]
    test_set.samples = full.samples[train_n + val_n :]

    loaders = {}
    for name, ds in [("train", train_set), ("val", val_set), ("test", test_set)]:
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(name == "train"),
        )
    return loaders
