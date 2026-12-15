"""Upload `dist/hf` to the Hugging Face Hub.

    $env:HF_TOKEN = "hf_..."          # token with write access
    python tools/push_to_hf.py Kushim-Jiang/ids-ocr

Creates the model repository if it does not exist and uploads the four files plus the
model card.  Nothing is uploaded when the token is missing.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dist" / "hf"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", help="e.g. Kushim-Jiang/ids-ocr")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    for name in ("model.safetensors", "config.json", "vocab.txt", "README.md"):
        if not (SRC / name).exists():
            raise SystemExit(f"missing {SRC / name}; run tools/build_hf_release.py first")

    api = HfApi(token=token)
    who = api.whoami()
    print(f"logged in as {who.get('name')}", flush=True)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(SRC),
        commit_message="Add IDS-OCR vitnest2 weights, config, vocabulary and model card",
    )
    print(f"https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
