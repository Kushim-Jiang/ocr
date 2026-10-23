"""Measure real OCR accuracy: does the predicted IDS resolve to the right character?

Token-level metrics are misleading for this model.  A prediction such as
``⿱⿱艹.口.十.`` vs the label ``⿱艹.⿱口.十.`` is *wrong* by string equality but
the downstream consumer only cares that both resolve to the same character.

Reported metrics
----------------
valid      : the decoded string parses as a single IDS expression
tree_eq    : predictions and label are structurally equivalent
             (``idsparser.semantic_loss.ids_tree_equivalent``)
char_acc   : the predicted IDS resolves to the ground-truth character
             (``composed`` in the label file) — this is the OCR metric

Usage::

    python -m tools.eval_ocr --ckpt ... --vocab ... --labels ... --samples 1000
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

from idsparser.parser import IDSParseError, load_ids, parse_node_with_pos
from model.semantic_loss import ids_tree_equivalent
from tools.eval_checkpoint import canonical
from model.dataset import split_samples
from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer


def parse_ok(s: str) -> bool:
    if not s:
        return False
    try:
        _, pos = parse_node_with_pos(s)
        return pos == len(s)
    except IDSParseError:
        return False


def build_model(ckpt: dict, tokenizer: IDSTokenizer) -> IDSOCRModel:
    cfg = ckpt.get("config")
    return IDSOCRModel(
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
        dropout=0.0,
    )


def load_entries(labels: Path, images: Path) -> list[dict]:
    out = []
    for line in labels.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        e = json.loads(line)
        if e.get("ids") and (images / e["file"]).exists():
            out.append(e)
    return out


def build_canon_table(labels: Path, cache_path: Path) -> dict[str, list[str]]:
    """Map fully-resolved IDS (stroke level) → the characters it can represent.

    Built from the label file itself, so the metric does not depend on how
    ``tests.test_inference`` simplifies trees and works for characters that the
    reverse index does not cover.
    """
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {k: v for k, v in raw.items()}
    db = load_ids("ids/ids_lv0.txt")
    table: dict[str, list[str]] = {}
    for line in labels.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        e = json.loads(line)
        s, ch = e.get("ids"), e.get("composed")
        if not s or not ch:
            continue
        c = canonical(s, db)
        if c is None:
            continue
        bucket = table.setdefault(c, [])
        if ch not in bucket:
            bucket.append(ch)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--labels", default="data_codecharts/labels.jsonl")
    ap.add_argument("--images", default="data_codecharts/images")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--split", default="legacy-val", choices=["all", "train", "val", "test", "legacy-val"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--cache", default="temp/canon_table.json")
    ap.add_argument("--json", default=None, help="write the metrics to this JSON file")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tokenizer = IDSTokenizer.load_vocab(args.vocab)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    rows = ckpt["model_state_dict"]["decoder.token_embed.weight"].shape[0]
    if rows != tokenizer.vocab_size:
        raise SystemExit(f"vocab mismatch: checkpoint has {rows} rows, vocab has {tokenizer.vocab_size}")

    model = build_model(ckpt, tokenizer).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    entries = load_entries(Path(args.labels), Path(args.images))
    if args.split == "legacy-val":
        cut = int(len(entries) * 0.9)
        pool = entries[cut : cut + int(len(entries) * 0.05)]
    else:
        train, val, test = split_samples(entries, 0.9, 0.05, seed=42)
        pool = {"all": entries, "train": train, "val": val, "test": test}[args.split]
    pool = list(pool)
    random.Random(7).shuffle(pool)
    pool = pool[: args.samples]

    cfg = ckpt.get("config")
    size = getattr(cfg, "image_size", 128)
    tf = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    table = build_canon_table(Path(args.labels), Path(args.cache))
    db = load_ids("ids/ids_lv0.txt")

    from tests.test_inference import _build_simplify_cache, _simplify_ids

    _build_simplify_cache()

    n = n_valid = n_tree = n_char = n_resolved = n_rl = 0
    examples: list[tuple[str, str, str, str]] = []
    for start in range(0, len(pool), args.batch_size):
        batch = pool[start : start + args.batch_size]
        imgs = torch.stack(
            [tf(Image.open(Path(args.images) / e["file"]).convert("L")) for e in batch]
        ).to(args.device)
        with torch.no_grad():
            gen = model.generate(imgs, max_len=getattr(cfg, "gen_max_len", 64))
        for e, row in zip(batch, gen):
            pred = tokenizer.decode(row.tolist(), strip_special=True)
            tgt = tokenizer.decode(tokenizer.encode(e["ids"], max_len=1024), strip_special=True)
            n += 1
            valid = parse_ok(pred)
            n_valid += valid
            composed = e.get("composed") or ""
            if valid:
                n_tree += ids_tree_equivalent(pred, tgt)
                # Granularity-invariant "real OCR" check: collapse the
                # prediction through the IDS database and see whether it names
                # the ground-truth character.
                resolved = _simplify_ids(pred)
                if composed and len(resolved) == 1 and resolved == composed:
                    n_rl += 1
                canon = canonical(pred, db)
                if canon is not None:
                    n_resolved += 1
                    names = table.get(canon, [])
                    if composed in names:
                        n_char += 1
                    elif len(examples) < args.show:
                        examples.append(("MISS", composed, pred, "".join(names[:3])))
                elif len(examples) < args.show:
                    examples.append(("UNRESOLVED", composed, pred, ""))
            elif len(examples) < args.show:
                examples.append(("INVALID", composed, pred, ""))

    metrics = {
        "samples": n,
        "valid": round(n_valid / n, 4),
        "tree_eq": round(n_tree / n, 4),
        "resolved": round(n_resolved / n, 4),
        "char_acc": round(n_char / n, 4),
        "char_acc_rl": round(n_rl / n, 4),
    }
    for k, v in metrics.items():
        print(f"{k:10s}: {v}")
    for err, ch, pred, got in examples:
        print("-" * 60)
        print(f"[{err}] expected {ch}  got {got}")
        print(f"   pred: {pred}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
