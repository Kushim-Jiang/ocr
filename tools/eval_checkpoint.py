"""Evaluate a checkpoint on a deterministic sample of the label set.

Usage::

    python -m tools.eval_checkpoint --ckpt checkpoints/ids_ocr_components_best.pt \
        --vocab data_codecharts/vocab.txt --samples 512

Reports target/prediction validity, exact token match, canonical character
accuracy (full stroke-level resolve, comparable across vocabularies), and
average tree similarity, plus a few failure examples.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from torchvision import transforms

from idsparser.parser import IDSParseError, _node_to_tree_str, _tree_similarity, load_ids, parse_node, parse_node_with_pos
from model.dataset import split_samples
from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer
from tools.partial_resolve import resolve_partial


def parse_ok(s: str) -> bool:
    if not s:
        return False
    try:
        _, pos = parse_node_with_pos(s)
        return pos == len(s)
    except IDSParseError:
        return False


def canonical(s: str, db) -> str | None:
    """Fully resolve *s* to stroke level and render it without suffixes.

    Tokenisation-agnostic form: a component-level and a stroke-level label
    for the same character canonicalise to the same string, so this is the
    metric to compare different vocabularies with.
    """
    try:
        node = parse_node(s)
    except IDSParseError:
        return None
    trees = resolve_partial(node, db, set())
    if not trees:
        return None
    return min((_node_to_tree_str(t) for t in trees), key=len)


def similarity(a: str, b: str) -> float:
    try:
        return _tree_similarity(parse_node(a), parse_node(b))
    except IDSParseError:
        return 0.0


def load_samples(labels_path: Path, images_dir: Path, n: int, seed: int, split: str) -> list[dict]:
    """Return *n* samples from the requested split of *labels_path*.

    Uses the same seeded shuffle as training (``model.dataset.split_samples``)
    so that "val" here is exactly the split the checkpoint was selected on.
    """
    entries = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        e = json.loads(line)
        if e.get("ids") is None:
            continue
        if not (images_dir / e["file"]).exists():
            continue
        entries.append(e)
    train, val, test = split_samples(entries, 0.9, 0.05, seed=42)
    if split == "legacy-val":
        # The split used before shuffling was introduced: a contiguous block
        # of the label file.  Needed to evaluate checkpoints trained that way.
        cut = int(len(entries) * 0.9)
        pool = entries[cut : cut + int(len(entries) * 0.05)]
    else:
        pool = {"all": entries, "train": train, "val": val, "test": test}[split]
    rng = random.Random(seed)
    picked = list(pool)
    rng.shuffle(picked)
    return picked[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--labels", default="data_codecharts/labels.jsonl")
    ap.add_argument("--images", default="data_codecharts/images")
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--split", default="val", choices=["all", "train", "val", "test", "legacy-val"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--show", type=int, default=10)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tokenizer = IDSTokenizer.load_vocab(args.vocab)
    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    cfg = ckpt.get("config")
    embed_rows = ckpt["model_state_dict"]["decoder.token_embed.weight"].shape[0]
    if embed_rows != tokenizer.vocab_size:
        raise SystemExit(
            f"vocabulary mismatch: checkpoint expects {embed_rows} tokens, {args.vocab} has {tokenizer.vocab_size}"
        )

    model = IDSOCRModel(
        vocab_size=tokenizer.vocab_size,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        pad_id=tokenizer.pad_id,
        img_size=getattr(cfg, "image_size", 128),
        embed_dim=getattr(cfg, "embed_dim", 256),
        enc_depth=getattr(cfg, "enc_depth", 6),
        dec_depth=getattr(cfg, "dec_depth", 6),
        num_heads=getattr(cfg, "num_heads", 8),
        max_seq_len=getattr(cfg, "max_seq_len", 128),
    ).to(args.device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing or unexpected:
        raise SystemExit(f"checkpoint mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
    model.eval()

    samples = load_samples(Path(args.labels), Path(args.images), args.samples, args.seed, args.split)
    tf = transforms.Compose(
        [
            transforms.Resize((getattr(cfg, "image_size", 128),) * 2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    db = load_ids("ids/ids_lv0.txt")
    n_valid = n_exact = n_char = n_tgt_valid = 0
    sim_sum = 0.0
    fails: list[tuple[str, str, str, str]] = []
    for start in range(0, len(samples), args.batch_size):
        batch = samples[start : start + args.batch_size]
        imgs = torch.stack([tf(Image.open(Path(args.images) / s["file"]).convert("L")) for s in batch])
        with torch.no_grad():
            gen = model.generate(imgs.to(args.device), max_len=getattr(cfg, "gen_max_len", 64))
        for s, row in zip(batch, gen):
            pred = tokenizer.decode(row.tolist(), strip_special=True)
            tgt = tokenizer.decode(tokenizer.encode(s["ids"], max_len=getattr(cfg, "max_seq_len", 128)), strip_special=True)
            ok = parse_ok(pred)
            n_valid += ok
            n_tgt_valid += parse_ok(tgt)
            if pred == tgt:
                n_exact += 1
            cp, ct = canonical(pred, db), canonical(tgt, db)
            if cp is not None and cp == ct:
                n_char += 1
            sim_sum += similarity(pred, tgt) if ok else 0.0
            if len(fails) < args.show and (not ok or pred != tgt):
                err = "INVALID" if not ok else "WRONG"
                fails.append((err, s["file"], pred, tgt))

    total = len(samples)
    print(f"samples       : {total}")
    print(f"target valid  : {n_tgt_valid / total:.4f}")
    print(f"pred valid    : {n_valid / total:.4f}")
    print(f"exact match   : {n_exact / total:.4f}")
    print(f"char accuracy : {n_char / total:.4f}  (full-resolve canonical match)")
    print(f"avg tree sim  : {sim_sum / total:.4f}")
    for err, orig, pred, tgt in fails:
        print("-" * 70)
        print(f"[{err}] file={orig}")
        print(f"  pred  : {pred}")
        print(f"  target: {tgt}")


if __name__ == "__main__":
    main()
