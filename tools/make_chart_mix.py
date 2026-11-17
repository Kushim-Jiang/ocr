"""Turn a directory of counterfactual compositions into a trainable mix.

`tools/gen_compose.py` writes `images/<n>.png` plus a label file whose `file` field is
relative to the compose dir.  The trainer wants a flat mixture whose image paths
resolve under `--extra-images`, and it wants the compositions interleaved with the
font rows, so this script does the two mechanical steps in one place:

    1. move `images/<n>.png` to `images/<tag>/<n>.png` and rewrite the label file
       (so `style_tag` can tell the round's rows from the fonts);
    2. append a slice of the font corpus and shuffle, producing one labels file.

    python -m tools.make_chart_mix --compose-dir data_compose_loop1 --tag comp1 \
        --font-rows 100000 --out temp/gen/mix_loop1.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--compose-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fonts", default="temp/gen/fonts_mix.jsonl")
    ap.add_argument("--font-rows", type=int, default=100000)
    ap.add_argument("--font-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mix-seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.compose_dir)
    dst = src / "images" / args.tag
    dst.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (src / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l]
    for r in rows:
        name = Path(r["file"]).name
        old = src / "images" / name
        if old.exists():
            os.replace(old, dst / name)
        r["file"] = f"images/{args.tag}/{name}"
    with (src / "labels.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fonts = [json.loads(l) for l in Path(args.fonts).read_text(encoding="utf-8").splitlines() if l]
    random.Random(args.font_seed).shuffle(fonts)
    mix = fonts[: args.font_rows] + rows
    random.Random(args.mix_seed).shuffle(mix)
    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} compositions + {min(args.font_rows, len(fonts))} font rows -> {args.out}")


if __name__ == "__main__":
    main()
