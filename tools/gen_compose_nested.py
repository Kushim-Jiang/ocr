"""Counterfactual glyphs with *multi-level* structure, not just two parts.

`tools/gen_compose.py` builds one operator applied to 2-3 character parts, so every
synthetic glyph is depth 1.  The holdout is nothing like that: it is 4,405 unseen
characters whose trees average 13.7 nodes over 7.6 leaves, and
`tools/leaf_coverage.py` shows **every leaf already occurs in training** -- the
generalisation being asked for is arrangement, at depth.

So this generator builds a real tree: an operator at the root, and each child either a
leaf (a real codechart character) or another operator, down to a sampled depth.  The
label is the tree written in the reference dialect (operators + character leaves,
which is what `labels_c150` holds), and the image is the tree rendered recursively
into the same 0.708 frame the codechart uses.

    python -m tools.gen_compose_nested --count 200000 --out-dir data_compose_nest \
        --max-depth 3 --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.gen_compose import COVERAGE, SEAM, SIZE, _paste, load_chart_parts  # noqa: E402

OPS = [("⿰", 2, "h", 0.55), ("⿱", 2, "v", 0.25), ("⿲", 3, "h", 0.05), ("⿳", 3, "v", 0.05),
       ("⿸", 2, "surround", 0.06), ("⿺", 2, "surround", 0.04)]
MAX_TOKENS = 48


def sample_tree(rng: random.Random, pool: list[str], depth: int, max_depth: int):
    """Half the time go deeper; a leaf is a whole character from the codechart pool."""
    can_split = depth < max_depth and rng.random() < 0.55
    if not can_split:
        return ("leaf", rng.choice(pool))
    op, n, axis, _ = rng.choices(OPS, weights=[o[3] for o in OPS])[0]
    kids = [sample_tree(rng, pool, depth + 1, max_depth) for _ in range(n)]
    return ("node", op, axis, kids)


def label_of(node, ids_of: dict[str, str]) -> str | None:
    if node[0] == "leaf":
        return ids_of.get(node[1])
    _, op, _axis, kids = node
    parts = [label_of(k, ids_of) for k in kids]
    if any(p is None for p in parts):
        return None
    return op + "".join(parts)


def count_leaves(node) -> int:
    if node[0] == "leaf":
        return 1
    return sum(count_leaves(k) for k in node[3])


def render(node, canvas, box, paths: dict[str, str], root: Path, rng: random.Random) -> bool:
    x0, y0, w, h = box
    if node[0] == "leaf":
        p = paths.get(node[1])
        if p is None:
            return False
        img = Image.open(root / p).convert("L")
        return _paste(canvas, img, x0, y0, w, h, fill=0.94)
    _, op, axis, kids = node
    n = len(kids)
    if axis in ("h", "v"):
        if n == 2:
            edges = [0.0, rng.uniform(0.34, 0.66), 1.0]
        else:
            wts = [max(0.18, 1 / 3 + rng.gauss(0, 0.07)) for _ in range(3)]
            s = sum(wts)
            edges = [0.0, wts[0] / s, (wts[0] + wts[1]) / s, 1.0]
        for k, kid in enumerate(kids):
            if axis == "h":
                sub = (x0 + int(w * edges[k]), y0, int(w * (edges[k + 1] - edges[k])) - SEAM, h)
            else:
                sub = (x0, y0 + int(h * edges[k]), w, int(h * (edges[k + 1] - edges[k])) - SEAM)
            if sub[2] < 8 or sub[3] < 8:
                return False
            if not render(kid, canvas, sub, paths, root, rng):
                return False
        return True
    # surround: the outer child fills the box, the inner one sits in the lower-right
    outer, inner = kids[0], kids[1]
    if not render(outer, canvas, box, paths, root, rng):
        return False
    side = int(min(w, h) * 0.52)
    dy = 0.30 if op == "⿸" else 0.16
    sub = (x0 + int(w * 0.38), y0 + int(h * dy), side, side)
    return render(inner, canvas, sub, paths, root, rng)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data_compose_nest")
    ap.add_argument("--count", type=int, default=200000)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--max-leaves", type=int, default=4)
    ap.add_argument("--max-label", type=int, default=40,
                    help="reject labels longer than this: a real character is 13.7 nodes and "
                         "about 17 tokens, so a 90-token tree is a different task, not a harder glyph")
    ap.add_argument("--parts-root", default="data_hi/images")
    ap.add_argument("--max-ids-chars", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ids_of: dict[str, str] = {}
    for line in Path("data_hi/labels_c150.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            r = json.loads(line)
            ids_of.setdefault(r["composed"], r["ids"])
    parts = load_chart_parts(args.max_ids_chars)["chart"]
    pool = sorted(parts)
    root = Path(args.parts_root)
    print(f"{len(pool)} leaf characters, trees to depth {args.max_depth}", flush=True)

    out_dir = Path(args.out_dir) / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    span = int(COVERAGE * SIZE)
    origin = (SIZE - span) // 2
    rng = random.Random(args.seed)
    rows = []
    tries = 0
    while len(rows) < args.count and tries < args.count * 40:
        tries += 1
        depth = rng.choice([1, 2, 2, 3, 3]) if args.max_depth >= 3 else rng.choice([1, 2])
        node = sample_tree(rng, pool, 0, min(depth, args.max_depth))
        if node[0] == "leaf":
            continue
        if count_leaves(node) > args.max_leaves:
            continue
        label = label_of(node, ids_of)
        if not label or len(label) > args.max_label:
            continue
        canvas = Image.new("L", (SIZE, SIZE), 255)
        if not render(node, canvas, (origin, origin, span, span), parts, root, rng):
            continue
        name = f"{len(rows):07d}.png"
        canvas.save(out_dir / name)
        rows.append({"file": f"images/{name}", "ids": label, "composed": ""})
        if len(rows) % 20000 == 0:
            print(f"  {len(rows)}", flush=True)

    with (Path(args.out_dir) / "labels.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["ids"]) for r in rows]
    print(f"{len(rows)} nested compositions -> {args.out_dir} "
          f"(mean label {np.mean(lens):.1f} chars, max {max(lens)})")


if __name__ == "__main__":
    main()
