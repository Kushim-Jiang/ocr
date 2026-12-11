"""Build page-context test pages from real Hanzihai glyph crops."""
from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COLS, ROWS = 4, 8
CELL_W, CELL_H = 300, 190
MARGIN_X, MARGIN_Y = 80, 60
PAGE_W = MARGIN_X * 2 + COLS * CELL_W
PAGE_H = MARGIN_Y * 2 + ROWS * CELL_H


def main() -> None:
    rows = [json.loads(l) for l in
            (REPO / "temp/hanzihai_16k/labels.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rows = [r for r in rows if not r.get("code") and r.get("ids")]
    random.Random(0).shuffle(rows)
    rows = rows[: COLS * ROWS * 20]
    (OUT / "pages").mkdir(parents=True, exist_ok=True)
    meta = []
    for p in range(0, len(rows), COLS * ROWS):
        chunk = rows[p:p + COLS * ROWS]
        page = Image.new("L", (PAGE_W, PAGE_H), 255)
        cells = []
        for i, r in enumerate(chunk):
            col, row = divmod(i, ROWS)
            x = MARGIN_X + col * CELL_W + (CELL_W - 128) // 2
            y = MARGIN_Y + row * CELL_H + (CELL_H - 128) // 2
            with Image.open(REPO / "temp/hanzihai_16k" / r["file"]) as im:
                im = im.convert("L").resize((128, 128), Image.BILINEAR)
            page.paste(im, (x, y))
            cells.append({"sn": r["sn"], "ziid": r["ziid"], "ids": r["ids"],
                          "box": [x, y, x + 128, y + 128]})
        idx = p // (COLS * ROWS)
        page.save(OUT / "pages" / f"page{idx:03d}.png")
        meta.append({"page": f"page{idx:03d}.png", "cells": cells})
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("pages", len(meta), "glyphs", sum(len(m["cells"]) for m in meta))


if __name__ == "__main__":
    main()
