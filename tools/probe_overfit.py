"""Minimal probe: can the generative pipeline overfit a handful of glyphs?

If loss does not fall to ~0 here, the problem is in the model/optimiser plumbing,
not in data volume or generalisation.

Usage::

    python -m tools.probe_overfit --n 4 --steps 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=96)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    root = Path(args.data_root)
    rows = [json.loads(ln) for ln in (root / args.labels).read_text(encoding="utf-8").splitlines() if ln]
    rows = [e for e in rows if e.get("ids") and e.get("composed")][: args.n]

    tok = IDSTokenizer.from_labels(e["ids"] for e in rows)
    tf = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    imgs = torch.stack([tf(Image.open(root / "images" / e["file"]).convert("L")) for e in rows])
    toks = torch.tensor([tok.encode(e["ids"], max_len=args.max_seq_len) for e in rows], dtype=torch.long)
    print(f"n={len(rows)} vocab={tok.vocab_size} shapes {imgs.shape} {toks.shape}")
    for e, t in zip(rows, toks):
        print("   ", e["composed"], e["ids"], "->", t.tolist()[:20])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        img_size=args.image_size,
        max_seq_len=args.max_seq_len,
    ).to(device)
    imgs, toks = imgs.to(device), toks.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    inp, tgt = toks[:, :-1], toks[:, 1:]
    for step in range(1, args.steps + 1):
        logits = model(imgs, inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=tok.pad_id)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        enc_gnorm = sum(
            float(p.grad.norm()) for p in model.encoder.parameters() if p.grad is not None
        )
        dec_gnorm = sum(
            float(p.grad.norm()) for p in model.decoder.parameters() if p.grad is not None
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == 1:
            print(
                f"  step {step:4d} loss {loss.item():.5f} "
                f"enc_grad {enc_gnorm:.3e} dec_grad {dec_gnorm:.3e}",
                flush=True,
            )

    model.eval()
    with torch.no_grad():
        pred = model.generate(imgs, max_len=args.max_seq_len)
    for e, p in zip(rows, pred):
        print(f"  {e['composed']}  gold={e['ids']}  pred={tok.decode(p.tolist(), strip_special=True)}")


if __name__ == "__main__":
    main()
