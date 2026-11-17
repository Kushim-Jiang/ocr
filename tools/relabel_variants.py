"""Relabel the Taiwan/Japan font renders with their *variant* decomposition.

The per-style breakdown of `vit3_best` (HISTORY 5.26) shows the dialect loss
(`vs_char - vs_ids`) is not uniform: G/B lose 1.5 points, T loses 7.2 and K loses
11.2.  Those are exactly the style families whose codechart source uses a *variant*
decomposition (the label lookup in `tools/generate_codecharts.py` maps T/K/J to their
own suffix before falling back to `*`/`.`), so a T-style glyph is supposed to be
written with the T decomposition.

The style-diversity corpus built earlier reuses one label per character for every
font (`tools/gen_font_glyphs.py`), which for the Taiwanese and Japanese faces teaches
the *wrong* variant.  This script re-derives the label per font family from the lv0
database with the same suffix order the codecharts used, and writes a relabelled
copy of the mix; rows whose character has no variant entry keep the shared label.

    python -m tools.relabel_variants --out temp/gen/fonts_mix_variant.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids  # noqa: E402
from idsparser.parser import _node_to_tree_str  # noqa: E402

# font-family prefix -> the IDS suffix its glyphs are drawn with
SUFFIX = {"t_": "T", "j_": "J"}


def resolve(db, char: str, suffix: str | None) -> str | None:
    keys = ([char + suffix] if suffix else []) + [char + "*", char + "."]
    for key in keys:
        trees = db.resolve(key)
        if trees:
            best = min(trees, key=lambda t: len(_node_to_tree_str(t)))
            return _node_to_tree_str(best).replace(" ", "").replace("\t", "")
    return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="temp/gen/fonts_mix.jsonl")
    ap.add_argument("--out", default="temp/gen/fonts_mix_variant.jsonl")
    args = ap.parse_args()

    db = load_ids("ids/ids_lv0.txt")
    cache: dict[tuple[str, str | None], str | None] = {}
    rows, changed = 0, 0
    with Path(args.labels).open(encoding="utf-8") as f, Path(args.out).open("w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rows += 1
            suffix = next((s for p, s in SUFFIX.items() if r["font"].startswith(p)), None)
            if suffix:
                key = (r["composed"], suffix)
                if key not in cache:
                    cache[key] = resolve(db, r["composed"], suffix)
                alt = cache[key]
                if alt and alt != r["ids"]:
                    r["ids"] = alt
                    changed += 1
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{rows} rows, {changed} relabelled with a variant-specific decomposition "
          f"({changed / max(rows, 1):.1%}) -> {args.out}")


if __name__ == "__main__":
    main()
