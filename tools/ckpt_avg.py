"""Average the weights of several checkpoints of the same architecture.

Fine-tuning runs that share a lineage end in nearby basins, and the average of the
last few checkpoints is often slightly better than any single one (the same effect
that makes checkpoint averaging standard in vision training).  It costs no GPU time
and one evaluation, so it belongs in the "free" bucket next to TTA.

Only checkpoints with the same architecture are accepted: shapes must match exactly
and the recorded ``args`` must agree on every geometry field.  A silently averaged
mismatch would produce a model that loads and scores worse for an unstated reason.

Usage
-----
    python -m tools.ckpt_avg --out temp/gen/avg.pt \
        --ckpts temp/gen/font1_best.pt temp/gen/font2_best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

GEOMETRY = ("image_size", "patch_size", "embed_dim", "enc_width", "enc_depths",
            "dec_depth", "num_heads", "max_seq_len", "enc_stages", "enc_window", "enc_pos")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    args = ap.parse_args()

    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    ref = cks[0]
    for path, ck in zip(args.ckpts[1:], cks[1:]):
        for key in GEOMETRY:
            a, b = (ref.get("args") or {}).get(key), (ck.get("args") or {}).get(key)
            if a != b:
                raise SystemExit(f"{path}: {key} is {b!r}, expected {a!r}")

    weights = args.weights or [1.0] * len(cks)
    if len(weights) != len(cks):
        raise SystemExit("--weights must match --ckpts in length")
    total = sum(weights)

    state = {}
    for key, tensor in ref["model_state_dict"].items():
        acc = torch.zeros_like(tensor, dtype=torch.float32)
        for w, ck in zip(weights, cks):
            other = ck["model_state_dict"].get(key)
            if other is None or other.shape != tensor.shape:
                raise SystemExit(f"{key}: shape mismatch across checkpoints")
            acc += w * other.float()
        state[key] = (acc / total).to(tensor.dtype)

    out = {
        "model_state_dict": state,
        "args": dict(ref.get("args") or {}),
        "epoch": max(int(ck.get("epoch") or 0) for ck in cks),
        "averaged_from": [str(p) for p in args.ckpts],
        "average_weights": weights,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"averaged {len(cks)} checkpoints -> {args.out}")
    print(json.dumps({"from": out["averaged_from"], "weights": weights}, ensure_ascii=False))


if __name__ == "__main__":
    main()
