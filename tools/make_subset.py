"""Create a restricted character subset for fast, decisive comparisons.

Usage::

    python -m tools.make_subset --chars 2000 --out labels_canon_sub.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_canon.jsonl")
    ap.add_argument("--chars", type=int, default=2000, help="keep this many characters (0 = all)")
    ap.add_argument("--max-images-per-char", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="labels_canon_sub.jsonl")
    ap.add_argument("--stroke-out", default="labels_canon_sub_stroke.jsonl")
    ap.add_argument("--stroke-labels", default="labels_canon_stroke.jsonl")
    args = ap.parse_args()

    root = Path(args.data_root)
    rows = [json.loads(line) for line in (root / args.labels).read_text(encoding="utf-8").splitlines() if line]
    stroke_rows = {
        e["file"]: e
        for e in (
            json.loads(line)
            for line in (root / args.stroke_labels).read_text(encoding="utf-8").splitlines()
            if line
        )
    }

    # Characters with the most variant images make the subset best sampled.
    counts = Counter(e["composed"] for e in rows)
    keep = {ch for ch, _ in counts.most_common(args.chars)} if args.chars else set(counts)
    print(f"{len(counts)} characters, keeping {len(keep)}")

    rng = random.Random(args.seed)
    per_char: dict[str, int] = {}
    picked = []
    by_char: dict[str, list[dict]] = {}
    for e in rows:
        if e["composed"] in keep:
            by_char.setdefault(e["composed"], []).append(e)
    for ch in sorted(by_char):
        group = by_char[ch]
        rng.shuffle(group)
        for e in group[: args.max_images_per_char]:
            picked.append(e)
    print(f"{len(picked)} images")

    for name, out, source in [
        ("components", args.out, {e["file"]: e for e in picked}),
        ("strokes", args.stroke_out, {f: stroke_rows[f] for f in (e["file"] for e in picked)}),
    ]:
        path = root / out
        with open(path, "w", encoding="utf-8") as f:
            for e in picked:
                f.write(json.dumps(source[e["file"]], ensure_ascii=False) + "\n")
        print(f"wrote {path} ({name})")


if __name__ == "__main__":
    main()
