"""Counterfactual arrangements: compose real parts into glyphs that are not characters.

Why this exists
---------------
Every training image so far belongs to a *character*, and a character's label is a
function of the character (HISTORY 5.6).  With 8.1 M parameters and 102 k characters
seen ~2.6 times each, memorising "image style -> whole label" is easier than
segmenting the glyph and naming the parts, and the training loss says so
(`fit 0.995` while free-running Ext J is 0.73).  A memorised mapping cannot help on
the 4,298 holdout characters, which is exactly why the holdout is hard.

A composition of two real parts into `⿰AB` is **not a character**: it appears in no
dictionary and in no training label.  Its only route to a correct answer is to
segment at the seam and name each part, which is the holdout task.
`tools/structure_readout.py` already tests that skill counterfactually (swap the
halves and see whether the answer changes); this is the same idea on the training
side.

Layout is the risk, not the style: HISTORY 5.5 lost all transfer from synthetic data
because the heuristic layout did not match real glyphs.  So the parts here are the
*real font renders* at the same 0.708 frame coverage, placed with a sampled split
ratio (0.34-0.66) and a thin white seam -- the two properties
`tools/train_gen.py:crop_operand` relies on to find component boundaries in real
renders.

Usage
-----
    python -m tools.gen_compose --count 150000 --workers 10
    python -m tools.gen_compose --count 2000 --out-dir temp/compose_smoke
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SIZE = 384
COVERAGE = 0.708  # measured glyph extent / frame in data_hi/images (HISTORY 5.21.3)
SEAM = 3  # px of white between parts, as a real render leaves
FONT_ROOT = Path("data_fonts384")
# `--chart-mode` composes from the codechart renders instead of the typefaces: same
# style as the holdout, which is the part the font compositions cannot supply.
# Operator mix follows the lv0 database's own frequency (README: ⿰ 55%, ⿱ 25%, ...).
OPS = [("⿰", 2, "h", 0.55), ("⿱", 2, "v", 0.25), ("⿲", 3, "h", 0.05), ("⿳", 3, "v", 0.05),
       ("⿸", 2, "surround", 0.06), ("⿺", 2, "surround", 0.04)]


def load_ids() -> dict[str, str]:
    ids_of: dict[str, str] = {}
    for line in Path("data_hi/labels_c150.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            r = json.loads(line)
            ids_of.setdefault(r["composed"], r["ids"])
    return ids_of


def load_chart_parts(max_ids_chars: int) -> dict[str, dict[str, str]]:
    """A single pseudo-font whose "renders" are the codechart images."""
    ids_of = load_ids()
    short = {c for c, s in ids_of.items() if len(s) <= max_ids_chars}
    parts: dict[str, str] = {}
    for line in Path("data_hi/labels_c150.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        if r["composed"] in short:
            parts.setdefault(r["composed"], r["file"])
    return {"chart": parts}


def load_parts(labels: Path, max_ids_chars: int) -> dict[str, dict[str, str]]:
    """font -> {character: relative image path}, for short-decomposition characters."""
    ids_of = load_ids()
    short = {c for c, s in ids_of.items() if len(s) <= max_ids_chars}
    parts: dict[str, dict[str, str]] = {}
    for line in labels.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        if r["composed"] in short:
            parts.setdefault(r["font"], {})[r["composed"]] = r["file"]
    return {f: m for f, m in parts.items() if len(m) >= 200}


def _paste(canvas, img, x0, y0, w, h, fill=0.9, stretch=True):
    """Place *img*'s ink into the region (x0,y0,w,h).

    ``stretch`` fills the region in both axes, which is what a real IDS layout does
    and what ``crop_operand`` assumes: a part of a ``⿰`` glyph spans the full height
    of the glyph and only its own slice of the width, so squeezing a square part
    into a narrow column is the *correct* geometry, not a distortion artefact.  The
    non-stretch mode keeps the aspect ratio and is used for the inner part of the
    enclosing operators.
    """
    from PIL import Image

    ink = Image.eval(img, lambda v: 255 - v).getbbox()
    if ink is None:
        return False
    sub = img.crop(ink)
    if stretch:
        nw, nh = max(1, int(w * fill)), max(1, int(h * fill))
    else:
        scale = (min(w, h) * fill) / max(sub.width, sub.height)
        nw, nh = max(1, int(sub.width * scale)), max(1, int(sub.height * scale))
    canvas.paste(sub.resize((nw, nh), Image.LANCZOS), (x0 + (w - nw) // 2, y0 + (h - nh) // 2))
    return True


def compose(job):
    """One font, ``count`` samples.  Returns [(name, label)], written by the parent."""
    font, start, count, seed = job
    from PIL import Image

    ids_of, paths = IDS, PARTS[font]
    pool = list(paths)
    rng = random.Random(seed)
    out_dir = Path(OUT_DIR) / "images"
    span = int(COVERAGE * SIZE)
    origin = (SIZE - span) // 2
    out = []
    for i in range(start, start + count):
        op, n, axis, _ = rng.choices(OPS, weights=[o[3] for o in OPS])[0]
        names = rng.sample(pool, n)
        # ``--char-labels`` names each part with its character instead of splicing
        # the part's stroke decomposition: that is the economical dialect the
        # compact checkpoint writes, and it makes the label one operator deep.
        if CHAR_LABELS:
            ids = names
        elif NAME_INV:
            ids = [c if c in NAME_INV else ids_of[c] for c in names]
        else:
            ids = [ids_of[c] for c in names]
        if sum(len(s) for s in ids) + 1 > 88:
            continue
        canvas = Image.new("L", (SIZE, SIZE), 255)
        ok = True
        if axis in ("h", "v"):
            if n == 2:
                edges = [0.0, rng.uniform(0.34, 0.66), 1.0]
            else:
                # Three independent draws from [0.34, 0.66] can land 0.34/0.35 and
                # leave the middle part one percent of the frame (seen in the smoke:
                # a lone stroke became a dotted vertical line).  Sampling around the
                # equal thirds with a floor is the real layout: ⿲/⿳ are near-thirds.
                w = [max(0.18, 1 / 3 + rng.gauss(0, 0.07)) for _ in range(3)]
                s = sum(w)
                edges = [0.0, w[0] / s, (w[0] + w[1]) / s, 1.0]
            for k, name in enumerate(names):
                img = Image.open(FONT_ROOT / paths[name]).convert("L")
                if axis == "h":
                    x0 = origin + int(span * edges[k])
                    w = int(span * (edges[k + 1] - edges[k])) - SEAM
                    ok = w > 6 and _paste(canvas, img, x0, origin, w, span, fill=0.94)
                else:
                    y0 = origin + int(span * edges[k])
                    h = int(span * (edges[k + 1] - edges[k])) - SEAM
                    ok = h > 6 and _paste(canvas, img, origin, y0, span, h, fill=0.94)
                if not ok:
                    break
        else:  # surround: outer part keeps the frame, inner part sits in a corner
            outer = Image.open(FONT_ROOT / paths[names[0]]).convert("L")
            inner = Image.open(FONT_ROOT / paths[names[1]]).convert("L")
            ok = _paste(canvas, outer, origin, origin, span, span, fill=0.94)
            box = int(span * 0.52)
            dy = 0.30 if op == "⿸" else 0.16
            ok = ok and _paste(canvas, inner, origin + int(span * 0.38),
                               origin + int(span * dy), box, box, fill=0.95, stretch=False)
        if not ok:
            continue
        name = f"{i:07d}.png"
        canvas.save(out_dir / name)
        out.append((name, op + "".join(ids)))
    return out


PARTS: dict[str, dict[str, str]] = {}
IDS: dict[str, str] = {}
OUT_DIR = "data_compose"
CHAR_LABELS = False
NAME_INV: set[str] = set()


def _allowed_parts(parts: dict[str, dict[str, str]], vocab: str) -> dict[str, dict[str, str]]:
    """Keep only fonts that still cover >=200 parts after the vocabulary filter."""
    if not vocab:
        return parts
    allowed = {ln for ln in Path(vocab).read_text(encoding="utf-8").splitlines()
               if len(ln) == 1 and not ln.isspace()}
    out = {f: {c: p for c, p in m.items() if c in allowed} for f, m in parts.items()}
    return {f: m for f, m in out.items() if len(m) >= 200}


def _init(labels: str, max_chars: int, out_dir: str, chart: bool = False, root: str = "",
          char_labels: bool = False, shallow: bool = False, parts_vocab: str = "",
          name_inventory: str = "") -> None:
    """Load the indexes once per worker: re-reading 800 k label rows per chunk is
    the whole cost of this generator otherwise."""
    global PARTS, IDS, OUT_DIR, FONT_ROOT, CHAR_LABELS, OPS, NAME_INV
    PARTS = load_chart_parts(max_chars) if chart else load_parts(Path(labels), max_chars)
    IDS, OUT_DIR = load_ids(), out_dir
    CHAR_LABELS = char_labels
    if name_inventory:
        # The compact training dialect: a part whose character is in the inventory
        # is written as that character, everything else is spelled with its stroke
        # decomposition.  Without this, a composition labels a common part in
        # strokes while the rest of the corpus names it, and the two targets
        # contradict each other.
        NAME_INV = {ln for ln in Path(name_inventory).read_text(encoding="utf-8").splitlines()
                    if len(ln) == 1 and not ln.isspace()}
    if parts_vocab:
        # Compose only from parts the model can actually name.  The raw font
        # coverage is full of rare Ext B glyphs, which no vocabulary token spells;
        # the compact vocabulary is the set of named parts (tools/build_compact.py).
        PARTS = _allowed_parts(PARTS, parts_vocab)
    if shallow:
        # Only the two-part layouts: the IRG WS2024 labels this set is built for
        # are one operator deep 92% of the time, and the existing nest/deep sets
        # already cover 4-9 levels.
        OPS = [("⿰", 2, "h", 0.55), ("⿱", 2, "v", 0.25),
               ("⿸", 2, "surround", 0.06), ("⿺", 2, "surround", 0.04),
               ("⿰", 2, "h", 0.05), ("⿱", 2, "v", 0.05)]
    if root:
        FONT_ROOT = Path(root)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-labels", default="temp/gen/fonts_mix.jsonl")
    ap.add_argument("--out-dir", default="data_compose")
    ap.add_argument("--count", type=int, default=150000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-ids-chars", type=int, default=26)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chart-parts", action="store_true",
                    help="compose from the codechart renders (same style as the holdout) instead of the fonts")
    ap.add_argument("--parts-root", default="data_fonts384")
    ap.add_argument("--char-labels", action="store_true",
                    help="label each part with its character (one operator deep), not its stroke decomposition")
    ap.add_argument("--shallow", action="store_true",
                    help="restrict to two-part layouts (the depth distribution of the WS2024 labels)")
    ap.add_argument("--parts-vocab", default="",
                    help="one-token-per-line vocabulary; only parts whose character is a token are used")
    ap.add_argument("--name-inventory", default="",
                    help="name a part when its character is in this vocabulary, else spell it "
                         "(the compact training dialect)")
    args = ap.parse_args()

    parts = (load_chart_parts(args.max_ids_chars) if args.chart_parts
             else load_parts(Path(args.font_labels), args.max_ids_chars))
    parts = _allowed_parts(parts, args.parts_vocab)
    print(f"parts: {len(parts)} fonts, {sum(len(m) for m in parts.values())} "
          f"(font, character) pairs", flush=True)

    out = Path(args.out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)

    # Balanced chunks: each font gets an equal share, in pieces of ~400 so the pool
    # stays busy and a failed chunk cannot lose a whole font.
    fonts = sorted(parts)
    per_font = max(1, args.count // len(fonts))
    jobs, idx = [], 0
    for f in fonts:
        left = per_font
        while left > 0:
            take = min(400, left)
            jobs.append((f, idx, take, args.seed * 100003 + idx))
            idx += take
            left -= take

    rows = []
    t0 = time.time()
    with Pool(args.workers, initializer=_init,
              initargs=(args.font_labels, args.max_ids_chars, args.out_dir, args.chart_parts,
                        "data_hi/images" if args.chart_parts else args.parts_root,
                        args.char_labels, args.shallow, args.parts_vocab, args.name_inventory)) as pool:
        for res in pool.imap_unordered(compose, jobs):
            rows.extend(res)
            if len(rows) // 20000 != (len(rows) - len(res)) // 20000:
                print(f"  {len(rows)} done ({time.time() - t0:.0f}s)", flush=True)
    with (out / "labels.jsonl").open("w", encoding="utf-8") as f:
        for name, label in rows:
            f.write(json.dumps({"file": f"images/{name}", "composed": "⿰", "ids": label},
                               ensure_ascii=False) + "\n")
    print(f"total {len(rows)} -> {out / 'labels.jsonl'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
