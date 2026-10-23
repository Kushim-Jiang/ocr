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
import random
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
        samples: list[dict] | None = None,
        labels_file: str = "labels.jsonl",
    ):
        self.data_root = Path(data_root)
        self.tokenizer = tokenizer
        self.image_size = image_size
        self.max_seq_len = max_seq_len

        # Load labels (unless a preloaded sample list is supplied)
        if samples is not None:
            self.samples = samples
        else:
            self.samples = load_label_entries(self.data_root, labels_file)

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

        # Encode IDS — sample one of the equivalent renderings when available.
        # A character has many equally correct IDS forms; fixing one as the
        # only target penalises the rest.
        targets = sample.get("targets") or [sample["ids"]]
        ids_str = targets[random.randrange(len(targets))] if len(targets) > 1 else targets[0]
        token_ids = self.tokenizer.encode(ids_str, max_len=self.max_seq_len)
        return image_t, torch.tensor(token_ids, dtype=torch.long)

def load_label_entries(data_root: str | Path, labels_file: str = "labels.jsonl") -> list[dict]:
    """Read ``labels.jsonl`` and keep entries whose image exists.

    Entries without an IDS label are skipped: they carry no training signal.
    """
    data_root = Path(data_root)
    labels_path = data_root / labels_file
    img_dir = data_root / "images"
    samples: list[dict] = []
    if labels_path.exists():
        lines = [ln for ln in labels_path.read_text(encoding="utf-8").strip().splitlines() if ln]
        for line in tqdm(lines, desc="Loading dataset", leave=False):
            entry = json.loads(line)
            if entry.get("ids") is None:
                continue
            if (img_dir / entry["file"]).exists():
                samples.append(entry)
    return samples


def split_samples(
    samples: list[dict],
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Deterministically shuffle and split samples into train/val/test.

    The label file is grouped by character (all variants of one character are
    adjacent), so slicing it without shuffling would put a contiguous range of
    codepoints into validation and make the split unrepresentative.
    """
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    train_n = int(n * train_ratio)
    val_n = int(n * val_ratio)
    return (
        shuffled[:train_n],
        shuffled[train_n : train_n + val_n],
        shuffled[train_n + val_n :],
    )


def create_dataloaders(
    data_root: str | Path,
    tokenizer,
    batch_size: int = 64,
    image_size: int = 128,
    max_seq_len: int = 128,
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    num_workers: int = 4,
    seed: int = 42,
    labels_file: str = "labels.jsonl",
):
    """Split the dataset into train/val/test loaders."""
    samples = load_label_entries(data_root, labels_file)
    train_samples, val_samples, test_samples = split_samples(samples, train_ratio, val_ratio, seed)

    loaders = {}
    for name, aug, part in [
        ("train", True, train_samples),
        ("val", False, val_samples),
        ("test", False, test_samples),
    ]:
        ds = IDSImageDataset(
            data_root,
            tokenizer,
            image_size,
            max_seq_len,
            augment=aug,
            samples=part,
        )
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(name == "train"),
        )
    return loaders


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
