"""重新生成 data_codecharts/labels.jsonl — 部分 resolve（部件级）。

不重新渲染图片（已有 269k 张），只重新生成 labels：
对每个 char_source，用 top-1000 部件做部分 resolve，
叶子若是常用部件(如 口.)则保留，否则压到笔画。

Usage:
    python -m tools.generate_component_labels
"""

from __future__ import annotations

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


def main():
    print("Loading IDS DB ...")
    db = load_ids("ids/ids_lv0.txt")
    components = load_top_components()
    print(f"  {len(db)} entries, {len(components)} components")

    lines = DATA_FILE.read_text(encoding="utf-8").splitlines()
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

        # 选最短的部分 resolve 树
        best = min(trees, key=len)
        labels.append({"file": f"{src}.png", "ids": best, "composed": char})

    out = OUT_DIR / "labels.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for e in labels:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with_ids = len(labels) - no_ids
    print(f"Done: {len(labels)} labels ({with_ids} with ids, {no_ids} none) -> {out}")


if __name__ == "__main__":
    main()
