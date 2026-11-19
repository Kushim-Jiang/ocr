"""Render the training inventory with real typefaces: a style-diversity set.

Why this exists
---------------
The holdout is *not* unseen characters: every one of its 4,298 characters also
appears in training, but only through the 12 style families of the Unicode code
charts.  The measured failure class is therefore not "new character" but
"component misread", and 19.3% of the 600-row misses are "structure right,
component wrong" (`docs/2026-11-16-tonight-decision.md` §2).  A component is a
shape, so the way to make its classifier robust is to show it in more shapes --
which is what `han2ids v0.5` did with three typefaces and what its authors
attribute +3.7 points to.

The label of an image is a pure function of the character (HISTORY §5.6), so the
font renders reuse the *exact* label string of the codechart renders instead of
re-deriving it from a variant lookup: a font does not tell us which IDS variant
the code chart picked, and a mismatched label would be worse than no data.

The frame convention is measured, not copied from a comment.  ``tools/render_hires.py``
*intends* to leave 4 units of padding, but its bounding box is computed from every
number in the SVG path (control points included), so the codechart renders actually
put the glyph across **70.8% of the frame** (measured on 1,500 images: p10 0.698,
p90 0.714, and every style family is within 0.695-0.714).  A font render scaled to
fill 98% of the frame would therefore present glyphs 1.4x larger than every image
the model has ever seen, which is not "another style" but another scale.  The font
renders are scaled to the same 0.708 coverage so the only new axis is the typeface.

Usage
-----
    python -m tools.gen_font_glyphs --out-dir data_fonts384 --size 384 --workers 12
    python -m tools.gen_font_glyphs --limit-fonts 6 --per-font 4000 --workers 12
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

COVERAGE = 0.708  # measured glyph extent / frame in data_hi/images, see the docstring
RENDER = 640  # rasterise at 640 px, then scale down: crisper thin strokes


def load_labels(path: Path) -> dict[str, str]:
    """character -> the label string its codechart renders use."""
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out.setdefault(row["composed"], row["ids"])
    return out


def font_cmap(path: str) -> set[int]:
    try:
        from fontTools.ttLib import TTFont

        tt = TTFont(path, fontNumber=0, lazy=True)
        cmap = tt.getBestCmap()
        tt.close()
        return set(cmap) if cmap else set()
    except Exception:
        return set()


def render_one(font_path: str, char: str, size: int, coverage: float = COVERAGE):
    """Font render at the codechart frame convention (glyph = ``coverage`` of the frame)."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_path, size=RENDER)
    canvas = Image.new("L", (RENDER * 2, RENDER * 2), 255)
    ImageDraw.Draw(canvas).text((RENDER // 2, RENDER // 2), char, fill=0, font=font)
    box = Image.eval(canvas, lambda v: 255 - v).getbbox()
    if not box:
        return None
    sub = canvas.crop(box)
    w, h = sub.size
    if w <= 0 or h <= 0:
        return None
    inner = coverage * size
    scale = inner / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    sub = sub.resize((nw, nh), Image.LANCZOS)
    out = Image.new("L", (size, size), 255)
    out.paste(sub, ((size - nw) // 2, (size - nh) // 2))
    return out


def run_font(job: tuple[str, str, list[str], int, str, float]) -> tuple[str, int]:
    """One font, its whole character list.  Writes a label shard."""
    font_path, font_id, chars, size, out_dir, coverage = job
    root = Path(out_dir)
    img_dir = root / "images" / font_id
    img_dir.mkdir(parents=True, exist_ok=True)
    shard = root / "shards" / f"{font_id}.jsonl"
    shard.parent.mkdir(parents=True, exist_ok=True)
    if shard.exists():
        return font_id, sum(1 for _ in shard.open(encoding="utf-8"))
    n = 0
    with shard.open("w", encoding="utf-8") as f:
        for i, char in enumerate(chars):
            try:
                img = render_one(font_path, char, size, coverage)
            except Exception:
                continue
            if img is None:
                continue
            name = f"{i:07d}.png"
            img.save(img_dir / name)
            f.write(json.dumps({"file": f"images/{font_id}/{name}", "composed": char,
                                "font": font_id}, ensure_ascii=False) + "\n")
            n += 1
    return font_id, n


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--char-labels", default="data_hi/labels_c150.jsonl")
    ap.add_argument("--fonts-root", default="temp/fonts")
    ap.add_argument("--out-dir", default="data_fonts384")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--per-font", type=int, default=40000)
    ap.add_argument("--limit-fonts", type=int, default=0)
    ap.add_argument("--min-chars", type=int, default=5000, help="skip fonts below this coverage")
    ap.add_argument("--skip-done", default="",
                    help="an existing render dir; fonts that already have a subdirectory there are "
                         "skipped, so adding styles costs only the new ones")
    ap.add_argument("--coverage", type=float, default=COVERAGE,
                    help="glyph extent as a fraction of the frame; 0.708 is what the codechart corpus measures")
    args = ap.parse_args()

    char_label = load_labels(Path(args.char_labels))
    chars = sorted(char_label)
    print(f"inventory {len(chars)} characters from {args.char_labels}", flush=True)

    fonts = sorted(
        p for p in Path(args.fonts_root).rglob("*") if p.suffix.lower() in {".ttf", ".ttc", ".otf"}
    )
    if args.limit_fonts:
        fonts = fonts[: args.limit_fonts]
    print(f"{len(fonts)} font files", flush=True)

    jobs = []
    done = set()
    if args.skip_done:
        done = {p.name for p in Path(args.skip_done, "images").glob("*") if p.is_dir()}
        print(f"{len(done)} fonts already rendered in {args.skip_done}", flush=True)
    for path in fonts:
        font_id = Path(path).parent.name + "_" + path.stem
        if font_id in done:
            continue
        cmap = font_cmap(str(path))
        have = [c for c in chars if ord(c) in cmap]
        if len(have) < args.min_chars:
            print(f"  skip {path.name}: covers {len(have)} inventory characters", flush=True)
            continue
        if args.per_font and len(have) > args.per_font:
            # Deterministic stride rather than a random sample: the same font
            # always yields the same subset, so a rerun is comparable.
            step = len(have) / args.per_font
            have = [have[int(i * step)] for i in range(args.per_font)]
        font_id = Path(path).parent.name + "_" + path.stem
        jobs.append((str(path), font_id, have, args.size, args.out_dir, args.coverage))
        print(f"  {font_id:34s} {len(have):6d} characters", flush=True)

    t0 = time.time()
    total = 0
    with Pool(args.workers) as pool:
        for font_id, n in pool.imap_unordered(run_font, jobs):
            total += n
            print(f"  done {font_id:34s} {n:6d}  ({time.time() - t0:.0f}s, total {total})", flush=True)

    # Merge the shards into one labels file with the ids joined from the inventory.
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged = out / "labels.jsonl"
    with merged.open("w", encoding="utf-8") as f:
        for shard in sorted((out / "shards").glob("*.jsonl")):
            for line in shard.open(encoding="utf-8"):
                row = json.loads(line)
                row["ids"] = char_label[row["composed"]]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"total {total} glyphs -> {merged}", flush=True)


if __name__ == "__main__":
    main()
