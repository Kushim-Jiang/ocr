"""Build a self-contained Hugging Face release folder from a checkpoint.

Default (v1.0): packages ``temp/gen/vitnest2_best.pt`` into ``dist/hf``.
Pass ``--ckpt/--vocab/--out/--version/--metrics-file`` for later releases, e.g.

    python tools/build_hf_release.py `
        --ckpt checkpoints/full2_synth_last.pt `
        --vocab temp/gen/full2_vocab.txt `
        --out dist/hf-v1.1 --version 1.1 `
        --metrics-file dist/hf-v1.1/metrics.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "dist" / "hf"
DEFAULT_CKPT = REPO / "temp/gen/vitnest2_best.pt"
DEFAULT_VOCAB = REPO / "temp/gen/vitnest2_vocab.txt"
DEFAULT_LICENSE = REPO / "dist/hf/LICENSE"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--version", default="1.0")
    ap.add_argument("--metrics-file", default="",
                    help="JSON file whose contents replace the config's metrics field")
    ap.add_argument("--output-language", default=(
        "stroke-level IDS (U+2FF0..U+2FFF operators, part characters, #(...) stroke programs)"))
    ap.add_argument("--license", default=str(DEFAULT_LICENSE))
    args = ap.parse_args()

    out = Path(args.out)
    ck = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    a = ck["args"]
    state = {k: v.contiguous() for k, v in ck["model_state_dict"].items()}

    metrics = {
        "extj_4405_rows_vs_char": 0.9344,
        "extj_4405_rows_vs_ids": 0.8883,
        "decode": "beam 4, grammar-constrained",
    }
    if args.metrics_file:
        metrics = json.loads(Path(args.metrics_file).read_text(encoding="utf-8"))

    config = {
        "architectures": ["IDSOCRModel"],
        "model_type": "ids-ocr",
        "version": args.version,
        "image_size": a.get("image_size", 224),
        "patch_size": a.get("patch_size", 16),
        "enc_vit": bool(a.get("enc_vit", False)),
        "enc_vit_name": a.get("enc_vit_model") or "vit_small_patch16_224.augreg_in21k_ft_in1k",
        "enc_pos": bool(a.get("enc_pos", False)),
        "enc_width": a.get("enc_width", 128),
        "enc_depths": a.get("enc_depths", [12]),
        "enc_window": a.get("enc_window", 8),
        "enc_stages": a.get("enc_stages", 0),
        "embed_dim": a.get("embed_dim", 256),
        "dec_depth": a.get("dec_depth", 3),
        "num_heads": a.get("num_heads", 8),
        "dropout": a.get("dropout", 0.1),
        "max_seq_len": a.get("max_seq_len", 96),
        "mem_pool": a.get("mem_pool", 1),
        "vocab_size": ck["vocab_size"],
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "unk_token_id": 3,
        "output_language": args.output_language,
        "metrics": metrics,
    }

    out.mkdir(parents=True, exist_ok=True)
    save_file(state, out / "model.safetensors",
              metadata={"format": "pt", "config": json.dumps(config)})
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    shutil.copyfile(Path(args.vocab), out / "vocab.txt")
    lic = Path(args.license)
    if lic.exists():
        shutil.copyfile(lic, out / "LICENSE")
    print("wrote", out, "tensors", len(state), "vocab", ck["vocab_size"])


if __name__ == "__main__":
    main()
