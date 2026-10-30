"""Where does a training step actually spend its time, and what makes it cheaper?

The whole project has always run in fp32 with hand-written attention, so the
tensor cores of any post-Volta card have never been used.  This measures real
optimiser steps on the real dataset, so a change can be accepted or rejected on
numbers instead of on the usual "mixed precision is faster" folk claim.

Reported per configuration: milliseconds per image, images per second, and peak
allocated memory.  ``ms/sample`` is the number the report has always used (8.63 at
128 px / patch 4 / 1024 tokens / batch 40), so a new row is directly comparable
with the old ones.

Usage::

    python -m tools.bench_step --batch-size 40 --amp off
    python -m tools.bench_step --batch-size 40 --amp bf16
    python -m tools.bench_step --batch-size 64 --amp bf16
    python -m tools.bench_step --batch-size 40 --amp bf16 --compile
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer
from tools.train_gen import GlyphDS, TrimCollate


def measure(args, tok, batches, amp_name: str, device) -> tuple[float, float]:
    """Run one configuration and return ``(ms/sample, peak MiB)``.

    A plain function, not a closure per configuration: capturing the model in a
    closure's default arguments kept every previous configuration's model alive,
    so repeated measurements ran out of memory and got slower and slower -- which
    looks exactly like "the optimised version is slower".
    """
    torch.set_float32_matmul_precision("high" if (args.tf32 or amp_name != "off") else "highest")
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32 or amp_name != "off")
    torch.backends.cudnn.allow_tf32 = bool(args.tf32 or amp_name != "off")
    amp_dtype = None
    if amp_name != "off" and device.type == "cuda":
        amp_dtype = torch.bfloat16 if amp_name == "bf16" else torch.float16

    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        img_size=args.image_size, patch_size=args.patch_size, embed_dim=args.embed_dim,
        enc_width=args.enc_width, enc_depths=(args.enc_depth,),
        enc_stages=args.enc_stages or None, dec_depth=args.dec_depth,
        num_heads=args.num_heads, max_seq_len=args.max_seq_len, enc_window=args.enc_window,
    ).to(device)
    if args.compile:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step(batch) -> None:
        images = batch["image"].to(device, non_blocking=True)
        tokens = batch["tokens"].to(device, non_blocking=True)
        ctx = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if amp_dtype is not None
            else torch.enable_grad()
        )
        with ctx:
            logits = model(images, tokens[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1),
            ignore_index=tok.pad_id,
        )
        (loss / args.accum).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for batch in batches[: args.warmup]:
        step(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    n = 0
    for batch in batches[args.warmup :]:
        step(batch)
        n += batch["image"].shape[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
    return dt / n * 1000, peak


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--patch-size", type=int, default=4)
    ap.add_argument("--enc-stages", type=int, default=1)
    ap.add_argument("--enc-depth", type=int, default=6)
    ap.add_argument("--enc-width", type=int, default=256)
    ap.add_argument("--enc-window", type=int, default=8)
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--dec-depth", type=int, default=3)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--amp", default="off",
                    help="comma list: off,bf16,fp16 -- measured in one process so the "
                         "desktop's own GPU load cannot bias one config against another")
    ap.add_argument("--tf32", action="store_true",
                    help="allow TF32 for fp32 matmuls. No dtype casts anywhere, so it costs "
                         "nothing the way autocast does; this is the flag that actually helps")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--rows", type=int, default=4000)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = IDSTokenizer.load_vocab(Path("temp/gen/s1_vocab.txt"))
    root = Path("data_hi") if args.image_size >= 128 else Path("data_codecharts")
    rows = [
        json.loads(line)
        for line in (root / "labels_c150.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ][: args.rows]

    ds = GlyphDS(rows, root / "images", tok, args.image_size, args.max_seq_len, True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        drop_last=True, pin_memory=True, collate_fn=TrimCollate(tok.pad_id))
    it = iter(loader)
    # Prefetch once: decoding PNGs is the loader's job, and letting it overlap
    # with the timed region would measure the disk.  A batch is ~40 x 128 x 128
    # floats (2.6 MB), so holding 40 of them is free.  Every configuration below
    # trains on exactly the same batches.
    batches = [next(it) for _ in range(args.warmup + args.steps)]
    tokens_per_image = (args.image_size // args.patch_size) ** 2 // (2 ** (args.enc_stages - 1))

    # Every configuration runs in this one process, alternating with the baseline,
    # because the desktop itself uses this GPU (a live wallpaper, the browser, the
    # compositor).  Comparing numbers taken in different processes measures the
    # desktop's load as much as the change.
    for amp_name in [a.strip() for a in args.amp.split(",") if a.strip()]:
        ms, peak = measure(args, tok, batches, amp_name, device)
        print(f"batch {args.batch_size:3d}  amp {amp_name:5s}  "
              f"tokens {tokens_per_image:5d}  ms/sample {ms:6.2f}  "
              f"img/s {1000 / ms:6.1f}  peak {peak:7.0f} MiB", flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
