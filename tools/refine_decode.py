"""Decode with correction: generate a candidate, then non-causally rewrite it.

Measured motivation
-------------------
The same checkpoint reaches 1.0000 whole-sequence accuracy when the true prefix is
supplied but only 0.7583 when generating freely.  The gap is not representation
quality -- the model knows the answer -- it is that a left-to-right decoder commits
to its first deviation and cannot go back.  Widening the beam does not help
(top-1 0.5750 -> 0.5900 from beam 1 to 16, while recall reaches 0.7250), because
the wrong prefixes are consistently wrong rather than merely mis-ranked.

So: let the model look at a complete, possibly-wrong sequence and rewrite it.
Every position sees the whole thing, so a wrong token can be repaired using
context from both sides.

Usage::

    python -m tools.refine_decode --checkpoint temp/gen/night1_best.pt \\
        --vocab temp/gen/night1_vocab.txt --splits extj --beam 4 --passes 2
"""

from __future__ import annotations

import argparse
import json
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


class DS(Dataset):
    def __init__(self, rows: list[dict], root: Path, size: int):
        self.rows = rows
        self.root = root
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
        return self.tf(Image.open(self.root / e["file"]).convert("L")), e["ids"]


@torch.no_grad()
def correct_pass(model, memory, tok, seqs: list[list[int]], valid: int) -> list[list[int]]:
    """One non-causal rewrite of each sequence."""
    if not seqs:
        return seqs
    width = max(len(s) for s in seqs)
    padded = [s + [tok.pad_id] * (width - len(s)) for s in seqs]
    ids = torch.tensor(padded, dtype=torch.long, device=memory.device)
    logits = model.decoder(ids, memory, causal=False)
    pred = logits.argmax(dim=-1)

    out: list[list[int]] = []
    for b, s in enumerate(seqs):
        n = len(s)
        new = pred[b, :n].tolist()
        # Keep BOS, and terminate at the first EOS so the result stays a sequence.
        if new:
            new[0] = tok.bos_id
        if tok.eos_id in new[1:]:
            new = new[: new.index(tok.eos_id, 1) + 1]
        else:
            new = new + [tok.eos_id]
        out.append(new)
    return out


@torch.no_grad()
def score_noncausal(corrector, memory, tok, seqs: list[list[int]]) -> torch.Tensor:
    """Non-causal log-likelihood of each sequence under the corrector."""
    width = max(len(s) for s in seqs)
    padded = [s + [tok.pad_id] * (width - len(s)) for s in seqs]
    ids = torch.tensor(padded, dtype=torch.long, device=memory.device)
    logp = torch.log_softmax(corrector.decoder(ids, memory, causal=False).float(), dim=-1)
    live = ids != tok.pad_id
    picked = logp.gather(-1, ids.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (picked * live).sum(dim=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--corrector", default="",
                    help="separate non-causal checkpoint for the correction pass. Must be a "
                         "different set of weights: training one model to rewrite sequences "
                         "non-causally destroys its autoregressive generation (measured 0.5883 -> "
                         "0.0000), so generator and corrector cannot share weights")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "extj"])
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--passes", type=int, default=1, help="number of correction passes")
    ap.add_argument("--mode", choices=["rewrite", "rerank"], default="rerank",
                    help="rewrite = replace the sequence with the corrector's output; rerank = keep "
                         "the beam candidates and pick the one the corrector scores highest. Rerank "
                         "cannot corrupt an already-correct candidate, so it is the safer use of a "
                         "corrector that is still imperfect")
    ap.add_argument("--max-samples", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data_root)
    tok = IDSTokenizer.load_vocab(args.vocab)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    a = ck.get("args", {})
    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        img_size=a.get("image_size", 64),
        embed_dim=a.get("embed_dim", 256),
        enc_depth=a.get("enc_depth", 2),
        dec_depth=a.get("dec_depth", 3),
        num_heads=a.get("num_heads", 8),
        max_seq_len=a.get("max_seq_len", 96),
        dropout=a.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    corrector = None
    if args.corrector:
        cc = torch.load(args.corrector, map_location=device, weights_only=False)
        corrector = IDSOCRModel(
            vocab_size=tok.vocab_size,
            bos_id=tok.bos_id,
            eos_id=tok.eos_id,
            pad_id=tok.pad_id,
            img_size=a.get("image_size", 64),
            embed_dim=a.get("embed_dim", 256),
            enc_depth=a.get("enc_depth", 2),
            dec_depth=a.get("dec_depth", 3),
            num_heads=a.get("num_heads", 8),
            max_seq_len=a.get("max_seq_len", 96),
            dropout=a.get("dropout", 0.1),
        ).to(device)
        corrector.load_state_dict(cc["model_state_dict"])
        corrector.eval()
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)

    rows = [json.loads(ln) for ln in (root / args.labels).read_text(encoding="utf-8").splitlines() if ln]
    rows = [e for e in rows if e.get("ids") and e.get("composed") and not is_extj(e["composed"])]
    import random

    random.Random(args.seed).shuffle(rows)
    hold = [
        json.loads(ln)
        for ln in (root / args.holdout_labels).read_text(encoding="utf-8").splitlines()
        if ln
    ]
    splits = {"val": rows[int(len(rows) * 0.97) :], "extj": hold, "train": rows}
    size = a.get("image_size", 64)
    max_len = a.get("max_seq_len", 96)

    for name in args.splits:
        data = splits[name][: args.max_samples]
        loader = DataLoader(DS(data, root / "images", size), batch_size=args.batch_size, num_workers=2)
        base_ok = cor_ok = total = oracle = 0
        t0 = time.time()
        for images, golds in loader:
            images = images.to(device)
            memory = model.encoder(images)
            seqs = constrained_beam(
                model, images, tok._id_to_token, tok.bos_id, tok.eos_id,
                beam=args.beam, max_len=max_len, grammar=gram, memory=memory,
                return_n=args.beam if (corrector is not None and args.mode == "rerank") else 1,
            )
            cur = list(seqs)
            if corrector is not None and args.mode == "rewrite":
                for _ in range(args.passes):
                    cur = correct_pass(corrector, memory, tok, cur, len(cur))
            elif corrector is not None and args.mode == "rerank":
                # Score every beam candidate with the non-causal corrector and take
                # the best. This only reorders what the generator already produced,
                # so a good candidate cannot be destroyed the way a rewrite can.
                B = images.shape[0]
                flat = [s for row in seqs for s in row]
                flat_mem = memory.repeat_interleave(len(seqs[0]), dim=0)
                sc = score_noncausal(corrector, flat_mem, tok, flat).view(B, -1)
                best = sc.argmax(dim=1).tolist()
                cur = [seqs[b][best[b]] for b in range(B)]
            for b, gold in enumerate(golds):
                total += 1
                p0 = tok.decode(seqs[b][0] if isinstance(seqs[b][0], list) else seqs[b], strip_special=True)
                p1 = tok.decode(cur[b][0] if isinstance(cur[b][0], list) else cur[b], strip_special=True)
                if p0 == gold or same_glyph(p0, gold):
                    base_ok += 1
                if p1 == gold or same_glyph(p1, gold):
                    cor_ok += 1
                if isinstance(seqs[b][0], list):
                    if any(
                        (t := tok.decode(c, strip_special=True)) == gold or same_glyph(t, gold)
                        for c in seqs[b]
                    ):
                        oracle += 1
        n = max(1, total)
        print(
            f"{name:6s} n={total:4d} generate {base_ok/n:.4f} -> {args.mode}({args.passes}) "
            f"{cor_ok/n:.4f}  delta {(cor_ok-base_ok)/n:+.4f}"
            + (f"  oracle-in-beam {oracle/n:.4f}" if oracle else "")
            + f"  ({time.time()-t0:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
