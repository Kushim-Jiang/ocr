"""Re-render the codecharts at a higher resolution.

The dataset images are 128x128.  A component inside a complex glyph is then
only ~30x30 pixels, so upscaling the crop (56 -> 72 -> ...) adds no information
and confusions between thin strokes (撇 vs 点, 竖钩 vs 提) cannot be resolved.

The source of truth is the SVG path, so the glyphs can simply be re-rendered
larger.  Output goes to a separate directory so the 128px set stays intact.

Usage::

    python -m tools.render_hires --size 384 --workers 16
"""

from __future__ import annotations

import argparse
import io
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _render_one(job: tuple[str, str, int, str]) -> tuple[str, bool]:
    name, path_data, size, out_dir = job
    import re

    import cairosvg
    from PIL import Image

    coords = re.findall(r"[-+]?\d+\.?\d*", path_data)
    nums = [float(c) for c in coords]
    if not nums:
        return name, False
    xs, ys = nums[0::2], nums[1::2]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    pad = 4.0
    cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2
    half = max(max_x - min_x, max_y - min_y) / 2 + pad
    viewbox = f"{cx - half} {cy - half} {half * 2} {half * 2}"
    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="{viewbox}">
  <rect width="100%" height="100%" fill="white"/>
  <path d="{path_data}" fill="black"/>
</svg>"""
    try:
        png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=size, output_height=size)
        img = Image.open(io.BytesIO(png))
        if img.mode == "RGBA":
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        img.convert("L").save(Path(out_dir) / name)
    except Exception:  # noqa: BLE001 - one bad path must not stop the batch
        return name, False
    return name, True


def _worker_init() -> None:
    from PIL import Image  # noqa: F401


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-file", default="temp/17.0.0.txt")
    ap.add_argument("--out-dir", default="data_hi/images")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, int, str]] = []
    for line in Path(args.data_file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        src, path_data = parts[0].strip(), parts[1].strip()
        name = f"{src}.png"
        if (out / name).exists():
            continue
        jobs.append((name, path_data, args.size, str(out)))
        if args.limit and len(jobs) >= args.limit:
            break

    print(f"{len(jobs)} glyphs to render at {args.size}px -> {out}")
    if not jobs:
        return

    from tqdm import tqdm

    ok = 0
    with Pool(args.workers) as pool:
        for name, good in tqdm(pool.imap_unordered(_render_one, jobs, chunksize=64), total=len(jobs)):
            if good:
                ok += 1
    print(f"rendered {ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
