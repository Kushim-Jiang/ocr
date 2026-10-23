"""Equal-budget A/B: component-level vs stroke-level targets.

Trains the same architecture on the same data subset for the same number of
epochs, once per label file, then evaluates both with
``tools.eval_checkpoint`` (canonical character accuracy is comparable across
vocabularies; token-level loss is not).

Usage::

    python -m tools.ab_component_vs_stroke --train 60000 --epochs 6
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=60000)
    ap.add_argument("--val", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--eval-samples", type=int, default=600)
    ap.add_argument("--out-dir", default="temp/ab")
    args = ap.parse_args()

    runs = [
        ("components", "labels.jsonl", "vocab.txt", "ab_comp_full"),
        ("strokes", "labels_stroke.jsonl", "vocab_labels_stroke.txt", "ab_stroke_full"),
    ]
    common = [
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--image-size", str(args.image_size),
        "--embed-dim", str(args.embed_dim),
        "--enc-depth", str(args.depth),
        "--dec-depth", str(args.depth),
        "--num-heads", str(args.heads),
        "--max-train-samples", str(args.train),
        "--max-val-samples", str(args.val),
        "--eval-interval", "1000000",
        "--save-dir", args.out_dir,
    ]

    results = {}
    for name, labels, vocab, run_name in runs:
        run("model.train", "--data-root", "data_codecharts", "--labels", labels, "--run-name", run_name, *common)
        proc = subprocess.run(
            [
                sys.executable, "-m", "tools.eval_checkpoint",
                "--ckpt", f"{args.out_dir}/{run_name}_best.pt",
                "--vocab", f"data_codecharts/{vocab}",
                "--labels", f"data_codecharts/{labels}",
                "--samples", str(args.eval_samples),
                "--split", "val",
                "--batch-size", "32",
                "--show", "0",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        print(proc.stdout, flush=True)
        results[name] = proc.stdout

    print("\n===== SUMMARY =====")
    for name, text in results.items():
        metrics = {}
        for line in text.splitlines():
            if ":" in line:
                k, _, v = line.partition(":")
                metrics[k.strip()] = v.strip()
        print(f"{name:12s} " + "  ".join(f"{k}={metrics.get(k, '?')}" for k in
              ["target valid", "pred valid", "exact match", "char accuracy", "avg tree sim"]))

    out = ROOT / args.out_dir / "ab_summary.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
