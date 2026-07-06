#!/usr/bin/env python3
"""Generate IDS data entries and/or rendered images for training.

Usage
-----
    # Generate 100000 labels only (fast)
    python generate.py --count 100000 --labels-only

    # Generate 1000 labels + rendered images
    python generate.py --count 1000 --render

    # Render existing labels into images
    python generate.py --render --labels data/train/labels.jsonl
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools.generate_training_data import build_pool, FastComposer
from tqdm import tqdm


def main():
    import argparse
    import random
    import time
    import json

    parser = argparse.ArgumentParser(description="Generate IDS OCR training data")
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--min-sc", type=int, default=3, help="Min strokes per component")
    parser.add_argument("--max-sc", type=int, default=10, help="Max strokes per component")
    parser.add_argument("--out-dir", default="data/train")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: time-based)")
    parser.add_argument("--ids-path", default="ids/ids_lv0.txt")
    parser.add_argument("--dump-path", default="temp/dump/dump_newest_only.txt")
    parser.add_argument("--labels-only", action="store_true", help="Only generate labels.jsonl, skip image rendering")
    parser.add_argument("--render", action="store_true", help="Render images after generating labels")
    parser.add_argument("--labels", default=None, help="Path to existing labels.jsonl to render (skip generation)")
    parser.add_argument("--font", choices=["sans", "serif"], default="sans")
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()

    random.seed(args.seed if args.seed is not None else int(time.time() * 1000) & 0xFFFFFFFF)

    # ── If rendering existing labels ──
    if args.labels and args.render:
        from kage.font.sans import Sans
        from kage.font.serif import Serif
        from ids2img.renderer import IDSRenderer

        font_cls = Serif if args.font == "serif" else Sans
        renderer = IDSRenderer(glyphwiki_dump=args.dump_path, font_cls=font_cls)

        labels_path = Path(args.labels)
        samples = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").strip().splitlines() if line]

        out_dir = Path(args.out_dir)
        img_dir = out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        for entry in tqdm(samples, desc="Rendering"):
            fname = entry["file"]
            if (img_dir / fname).exists():
                continue
            try:
                img = renderer.render_ids(entry["composed"], image_size=args.image_size)
                img.save(str(img_dir / fname))
            except Exception as e:
                print(f"  Failed {fname}: {e}")

        print(f"Images -> {img_dir}")
        return

    # ── Generate new data ──
    print("Building component pool ...")
    pool = build_pool(args.ids_path, args.min_sc, args.max_sc)
    print(f"Pool: {len(pool)} chars")

    print("Building composer ...")
    t0 = time.time()
    composer = FastComposer(pool)
    print(f"Ready in {time.time()-t0:.2f}s")

    print(f"Generating {args.count} compositions ...")
    t0 = time.time()
    samples = composer.generate(args.count)
    dt = time.time() - t0
    print(f"Rate: {len(samples)/dt:.0f} compositions/s")

    for composed, _ in samples[:3]:
        print(f"  {composed}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Render first (if requested), then write labels only for rendered images
    rendered: list[tuple[str, str, str]] = []  # (fname, composed, ids)

    if args.render:
        from kage.font.sans import Sans
        from kage.font.serif import Serif
        from ids2img.renderer import IDSRenderer

        font_cls = Serif if args.font == "serif" else Sans
        renderer = IDSRenderer(glyphwiki_dump=args.dump_path, font_cls=font_cls)

        img_dir = out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        for idx, (composed, label) in enumerate(tqdm(samples, desc="Rendering")):
            fname = f"syn_{idx:06d}.png"
            try:
                img = renderer.render_ids(composed, image_size=args.image_size)
                img.save(str(img_dir / fname))
                rendered.append((fname, composed, label))
            except Exception:
                pass

        print(f"Images -> {img_dir} ({len(rendered)} files)")
    else:
        # Labels only — trust all samples
        for idx, (composed, label) in enumerate(samples):
            rendered.append((f"syn_{idx:06d}.png", composed, label))

    # Write labels (only for successfully rendered images)
    fp = out_dir / "labels.jsonl"
    with open(fp, "w", encoding="utf-8") as f:
        for fname, composed, label in rendered:
            f.write(json.dumps({"file": fname, "ids": label, "composed": composed}, ensure_ascii=False) + "\n")
    print(f"Labels -> {fp} ({len(rendered)} entries)")


if __name__ == "__main__":
    main()
