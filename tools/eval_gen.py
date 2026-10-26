"""Evaluate a generative image->IDS checkpoint with equivalence-aware accuracy.

Two numbers are reported for every split:

``strict``  the generated string equals the stored label byte for byte;
``equiv``   the generated string describes the same glyph, allowing the
            re-bracketing / re-granularity freedom that IDS itself has
            (``树`` = ``⿰木d对`` = ``⿰权寸`` = ``⿲木又d寸``).

``strict`` systematically understates recognition, because a model that writes
``⿰权寸`` has identified the character perfectly.

Usage::

    python -m tools.eval_gen --checkpoint temp/gen/ab_single_last.pt \
        --vocab temp/gen/ab_single_vocab.txt --splits val extj --max-samples 400
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.target_set import same_glyph

EXTJ = (0x323B0, 0x3347F)


def is_extj(ch: str) -> bool:
    return bool(ch) and EXTJ[0] <= ord(ch[0]) <= EXTJ[1]


class SimpleDS(Dataset):
    def __init__(self, rows: list[dict], img_dir: Path, size: int):
        self.rows = rows
        self.img_dir = img_dir
        self.tf = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        e = self.rows[i]
        img = Image.open(self.img_dir / e["file"]).convert("L")
        return self.tf(img), e["ids"]


@torch.no_grad()
def beam_decode(model, images, bos: int, eos: int, beam: int = 5, max_len: int = 96):
    B = images.shape[0]
    memory = model.encoder(images)
    mem = memory.repeat_interleave(beam, dim=0)
    seq = torch.full((B * beam, 1), bos, dtype=torch.long, device=images.device)
    scores = torch.full((B * beam,), -1e9, device=images.device)
    scores[::beam] = 0.0
    alive = torch.ones(B * beam, dtype=torch.bool, device=images.device)

    for _ in range(max_len - 1):
        T = seq.shape[1]
        x = model.decoder.token_embed(seq) + model.decoder.pos_embed[:, :T, :]
        mask = model.decoder._causal_mask(T, images.device)
        for block in model.decoder.blocks:
            x = block(x, mem, self_mask=mask)
        logits = model.decoder.lm_head(model.decoder.norm(x))[:, -1, :]
        logp = torch.log_softmax(logits, dim=-1)
        cand = scores.unsqueeze(1) + logp
        cand[~alive] = -1e9
        cand = cand.view(B, beam * cand.shape[1])
        topk_s, topk_i = cand.topk(beam, dim=1)
        parent = torch.div(topk_i, logp.shape[1], rounding_mode="floor")
        token = topk_i % logp.shape[1]
        new_seq = torch.empty((B, beam, T + 1), dtype=torch.long, device=images.device)
        for b in range(B):
            base = b * beam
            for k in range(beam):
                new_seq[b, k, :T] = seq[base + parent[b, k]]
                new_seq[b, k, T] = token[b, k]
        seq = new_seq.view(B * beam, T + 1)
        scores = topk_s.view(B * beam)
        alive = seq[:, -1] != eos
        if not alive.any():
            break

    out = []
    seqv = seq.view(B, beam, -1).cpu()
    scv = scores.view(B, beam).cpu()
    for b in range(B):
        best_k, best_s = 0, -1e18
        for k in range(beam):
            s = seqv[b, k].tolist()
            sc = float(scv[b, k]) if eos in s else float(scv[b, k]) - 5.0
            if sc > best_s:
                best_s, best_k = sc, k
        s = seqv[b, best_k].tolist()
        if eos in s:
            s = s[: s.index(eos) + 1]
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--splits", nargs="+", default=["val", "extj"])
    ap.add_argument("--max-samples", type=int, default=400)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--show-errors", type=int, default=8)
    ap.add_argument("--grammar", action="store_true", default=True,
                    help="restrict decoding to well-formed IDS (default on)")
    ap.add_argument("--no-grammar", dest="grammar", action="store_false")
    ap.add_argument("--len-alpha", type=float, default=0.0,
                    help="length normalisation exponent for beam scoring")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data_root)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ca = ck.get("args", {})
    tok = IDSTokenizer.load_vocab(args.vocab)

    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        img_size=ca.get("image_size", 128),
        embed_dim=ca.get("embed_dim", 256),
        enc_depth=ca.get("enc_depth", 4),
        dec_depth=ca.get("dec_depth", 4),
        num_heads=ca.get("num_heads", 8),
        max_seq_len=ca.get("max_seq_len", 96),
        dropout=ca.get("dropout", 0.1),
        enc_stages=ca.get("enc_stages"),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    rows = [json.loads(ln) for ln in (root / args.labels).read_text(encoding="utf-8").splitlines() if ln]
    rows = [e for e in rows if e.get("ids") and e.get("composed") and not is_extj(e["composed"])]
    random.Random(args.seed).shuffle(rows)
    val_rows = rows[int(len(rows) * 0.97) :]
    hold_rows = [
        json.loads(ln) for ln in (root / args.holdout_labels).read_text(encoding="utf-8").splitlines() if ln
    ]
    splits = {"val": val_rows, "extj": hold_rows, "train": rows}
    size = ca.get("image_size", 128)

    for name in args.splits:
        data = splits[name][: args.max_samples]
        loader = DataLoader(
            SimpleDS(data, root / "images", size),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
        )
        strict = equiv = total = topk = 0
        errs: list[tuple[str, str, str]] = []
        t0 = time.time()
        gram = IdsGrammar(tok._id_to_token, tok.eos_id) if args.grammar else None
        id2tok = tok._id_to_token
        for images, golds in loader:
            images = images.to(device)
            if gram is not None:
                seqs = constrained_beam(
                    model, images, id2tok, tok.bos_id, tok.eos_id,
                    beam=args.beam, max_len=ca.get("max_seq_len", 96),
                    len_alpha=args.len_alpha, grammar=gram,
                    return_n=args.beam, memory=model.encoder(images),
                )
            else:
                seqs = beam_decode(model, images, tok.bos_id, tok.eos_id, args.beam, ca.get("max_seq_len", 96))
            for entry, gold in zip(seqs, golds):
                if entry and isinstance(entry[0], int):
                    entry = [entry]
                texts = [tok.decode(c, strip_special=True) for c in entry]
                pred = texts[0]
                total += 1
                if pred == gold:
                    strict += 1
                    equiv += 1
                elif same_glyph(pred, gold):
                    equiv += 1
                else:
                    if len(errs) < args.show_errors:
                        errs.append((gold, pred, ""))
                if any(t == gold or same_glyph(t, gold) for t in texts if t):
                    topk += 1
        print(
            f"{name:6s} n={total:4d} strict={strict/max(1,total):.4f} "
            f"equiv={equiv/max(1,total):.4f} top{args.beam}={topk/max(1,total):.4f} "
            f"({time.time()-t0:.0f}s)",
            flush=True,
        )
        for gold, pred, _ in errs:
            print(f"    gold={gold}  pred={pred}", flush=True)


if __name__ == "__main__":
    main()
