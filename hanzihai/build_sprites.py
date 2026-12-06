r"""把《汉字海》全部字头切成 128×128 雪碧图（16×16 一张 sheet）。

    python hanzihai/build_sprites.py --workers 4

输出到 `open-data/hanzihai/sprites/`：
    manifest.ndjson   {"id","sh","x","y","w","h"}
    sheets/*.png
    README.md
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

from PIL import Image

CELL = 128
GRID = 16
SHEET = CELL * GRID

ROOT = Path(__file__).resolve().parent
OUT = Path(r"D:\AtomGit\open-data\hanzihai\sprites")


def worker(wid: int, pages: list[int], out: Path) -> tuple[int, int]:
    from data import EntryStore
    from pdf import GlyphStore

    store = EntryStore()
    glyphs = GlyphStore(page_cache=2)
    rows = [r for r in store.entries if r["page"] in pages]
    rows.sort(key=lambda r: r["entry"])
    (out / "parts").mkdir(parents=True, exist_ok=True)
    manifest = []
    sheet_idx = 0
    canvas = Image.new("1", (SHEET, SHEET), 1)
    used = 0
    saved = 0
    missing = 0
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        im = glyphs.display(r, size=CELL)
        if im is None:
            missing += 1
            continue
        x = (used % GRID) * CELL
        y = (used // GRID) * CELL
        canvas.paste(im.convert("1", dither=Image.Dither.NONE), (x, y))
        sh = f"HZ_{wid}_{sheet_idx:03d}.png"
        manifest.append({"id": r["ziid"], "sh": sh, "x": x, "y": y, "w": CELL, "h": CELL})
        used += 1
        if used == GRID * GRID:
            canvas.save(out / "sheets" / sh, "PNG", optimize=True)
            saved += 1
            sheet_idx += 1
            canvas = Image.new("1", (SHEET, SHEET), 1)
            used = 0
        if i % 2000 == 0:
            print(f"[w{wid}] {i}/{len(rows)}  {i / max(1, time.time() - t0):.1f}/s", flush=True)
    if used:
        sh = f"HZ_{wid}_{sheet_idx:03d}.png"
        # 最后一张：manifest 里已按 sh 写了；保存整张即可（多余格为白）
        canvas.save(out / "sheets" / sh, "PNG", optimize=True)
        saved += 1
    (out / "parts" / f"part_{wid}.ndjson").write_text(
        "".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in manifest),
        encoding="utf-8")
    print(f"[w{wid}] done {len(rows)} glyphs, {saved} sheets, missing {missing}", flush=True)
    return len(manifest), missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--clean", action="store_true", help="先清空目标目录")
    ap.add_argument("--limit-pages", type=int, default=0, help="只做前 N 页（调试）")
    args = ap.parse_args()
    out = Path(args.out)
    if args.clean and out.exists():
        shutil.rmtree(out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(parents=True, exist_ok=True)

    from data import EntryStore
    store = EntryStore()
    pages = sorted({r["page"] for r in store.entries})
    if args.limit_pages:
        pages = pages[: args.limit_pages]
    buckets = [[] for _ in range(args.workers)]
    for i, p in enumerate(pages):
        buckets[i % args.workers].append(p)
    print(f"{len(store.entries):,} glyphs, {len(pages):,} pages -> {args.workers} workers", flush=True)

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        results = [pool.apply_async(worker, (i, buckets[i], out)) for i in range(args.workers)]
        totals = [r.get() for r in results]
    manifest = []
    for p in sorted((out / "parts").glob("part_*.ndjson")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                manifest.append(json.loads(line))
    manifest.sort(key=lambda r: r["id"])
    (out / "manifest.ndjson").write_text(
        "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in manifest),
        encoding="utf-8")
    shutil.rmtree(out / "parts", ignore_errors=True)
    (out / "README.md").write_text(
        "# 汉字海书影雪碧图\n\n"
        "《汉字海》（2018）正文 102,434 条字头的 128×128 书影切图，按 ziid 索引。\n\n"
        "- `manifest.ndjson`：`id(ziid), sh(sheet), x, y, w, h`\n"
        "- `sheets/*.png`：16×16 格，每格 128×128，白底黑字\n\n"
        "由 `D:\\Github\\ocr\\hanzihai\\build_sprites.py` 从扫描 PDF 生成。\n",
        encoding="utf-8")
    print(f"manifest {len(manifest):,} rows -> {out}", flush=True)
    print("missing total", sum(m for _, m in totals), flush=True)


if __name__ == "__main__":
    main()
