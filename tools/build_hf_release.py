"""Build a self-contained Hugging Face release folder from the best checkpoint."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "dist" / "hf"

ck = torch.load(REPO / "temp/gen/vitnest2_best.pt", map_location="cpu", weights_only=False)
args = ck["args"]
state = {k: v.contiguous() for k, v in ck["model_state_dict"].items()}

config = {
    "architectures": ["IDSOCRModel"],
    "model_type": "ids-ocr",
    "image_size": args["image_size"],
    "patch_size": args["patch_size"],
    "enc_vit": args["enc_vit"],
    "enc_vit_name": args.get("enc_vit_model") or "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "enc_pos": args["enc_pos"],
    "enc_width": args["enc_width"],
    "enc_depths": args["enc_depths"],
    "enc_window": args["enc_window"],
    "embed_dim": args["embed_dim"],
    "dec_depth": args["dec_depth"],
    "num_heads": args["num_heads"],
    "max_seq_len": args["max_seq_len"],
    "vocab_size": ck["vocab_size"],
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "unk_token_id": 3,
    "output_language": "stroke-level IDS (U+2FF0..U+2FFF operators, part characters, #(...) stroke programs)",
    "metrics": {
        "extj_4405_rows_vs_char": 0.9344,
        "extj_4405_rows_vs_ids": 0.8883,
        "decode": "beam 4, grammar-constrained",
    },
}

OUT.mkdir(parents=True, exist_ok=True)
save_file(state, OUT / "model.safetensors", metadata={"format": "pt", "config": json.dumps(config)})
(OUT / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
shutil.copyfile(REPO / "temp/gen/vitnest2_vocab.txt", OUT / "vocab.txt")
print("wrote", OUT, "tensors", len(state))
