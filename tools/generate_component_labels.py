"""Generate ``labels.jsonl`` from the lv0 IDS database.

Two modes:

``--components top1000``
    Partial resolve: stop decomposing at common lv0 components
    (``data/top1000_components.txt``).  Shorter targets, component-level
    vocabulary.

``--components none``
    Full resolve down to stroke primitives.  Used as the control run.

Images are not re-rendered; only the label file changes.

Usage::

    python -m tools.generate_component_labels --components top1000
    python -m tools.generate_component_labels --components none --out labels_stroke.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids
from tools.partial_resolve import load_top_components, partial_resolve_key

DATA_FILE = Path("temp/17.0.0.txt")
OUT_DIR = Path("data_codecharts")
VARIANT_TO_SUFFIX = {"G": "."}
FALLBACK_SUFFIXES = ["*", "."]


def parse_char_source(src: str) -> tuple[str, str]:
    if "_" in src:
        char, variant = src.rsplit("_", 1)
    else:
        char, variant = src, ""
    return char, variant


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", default="top1000", choices=["top1000", "none"])
    ap.add_argument("--data-file", default=str(DATA_FILE))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--out", default="labels.jsonl", help="Label file name inside --out-dir")
    args = ap.parse_args()

    print("Loading IDS DB ...")
    db = load_ids("ids/ids_lv0.txt")
    components = load_top_components() if args.components == "top1000" else set()
    print(f"  {len(db)} entries, {len(components)} components")

    lines = Path(args.data_file).read_text(encoding="utf-8").splitlines()
    print(f"  {len(lines)} data lines")

    labels = []
    no_ids = 0
    for line in tqdm(lines, desc="Generating"):
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        src, _ = parts
        char, variant = parse_char_source(src)

        suffix = VARIANT_TO_SUFFIX.get(variant, variant)
        trees = partial_resolve_key(db, char + suffix, components)
        if not trees:
            for fb in FALLBACK_SUFFIXES:
                trees = partial_resolve_key(db, char + fb, components)
                if trees:
                    break
        if not trees:
            no_ids += 1
            labels.append({"file": f"{src}.png", "ids": None, "composed": char})
            continue

        # Shortest tree = most components kept (fewest remaining strokes)
        best = min(trees, key=len)
        labels.append({"file": f"{src}.png", "ids": best, "composed": char})

    out = Path(args.out_dir) / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for e in labels:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with_ids = len(labels) - no_ids
    print(f"Done: {len(labels)} labels ({with_ids} with ids, {no_ids} none) -> {out}")


if __name__ == "__main__":
    main()

