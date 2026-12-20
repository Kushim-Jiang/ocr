"""Upload a built release folder to the Hugging Face Hub.

    $env:HF_TOKEN = "hf_..."          # token with write access
    python tools/push_to_hf.py Kushim-Jiang/ids-ocr --src dist/hf-v1.1 \
        --commit-message "Release v1.1: full2_synth compact IDS model" --tag v1.1

The default source is ``dist/hf`` and the default repository is not implied:
pass the repo id.  Nothing is uploaded when the token is missing (unless a
cached token is available to huggingface_hub).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "dist" / "hf"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", help="e.g. Kushim-Jiang/ids-ocr")
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--commit-message", default="Update IDS-OCR release")
    ap.add_argument("--tag", default="", help="create a git tag on the uploaded commit")
    args = ap.parse_args()

    src = Path(args.src)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    for name in ("model.safetensors", "config.json", "vocab.txt", "README.md"):
        if not (src / name).exists():
            raise SystemExit(f"missing {src / name}; run tools/build_hf_release.py first")

    api = HfApi(token=token)
    who = api.whoami()
    print(f"logged in as {who.get('name')}", flush=True)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    info = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(src),
        commit_message=args.commit_message,
    )
    print(f"uploaded: {info}", flush=True)
    if args.tag:
        api.create_tag(repo_id=args.repo_id, tag=args.tag, repo_type="model",
                       tag_message=args.commit_message)
        print(f"tagged {args.tag}", flush=True)
    print(f"https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
