"""批量预跑《汉字海》字头的两个模型（可中断续跑）。

    python hanzihai/prefetch.py                 # 全量，跳过已有缓存
    python hanzihai/prefetch.py --limit 2000    # 先跑前 2000 条
    python hanzihai/prefetch.py --start 5000 --limit 1000

结果追加到 hanzihai/data/predictions.ndjson，前端会直接读缓存。
不跑满也能用：前端按页请求时同样会自动补跑当前页。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import EntryStore
from pdf import GlyphStore
from predictor import Predictor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1, help="书内条目号（1-based）")
    ap.add_argument("--limit", type=int, default=0, help="0 = 到末尾")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hh-dir", default="")
    ap.add_argument("--pdf", default="")
    ap.add_argument("--all", action="store_true", help="已有缓存的也重跑（不推荐）")
    args = ap.parse_args()

    store = EntryStore(Path(args.hh_dir) if args.hh_dir else None)
    glyphs = GlyphStore(Path(args.pdf) if args.pdf else None)
    pred = Predictor()
    if not glyphs.available:
        raise SystemExit(f"PDF 不可用：{glyphs.pdf_path}")

    rows = [r for r in store.entries if r["entry"] >= args.start]
    if args.limit:
        rows = rows[: args.limit]
    if not args.all:
        rows = [r for r in rows if pred.get(r["ziid"]) is None]
    total = len(rows)
    print(f"待跑 {total:,} 条（缓存已有 {pred.cached:,}）", flush=True)
    if not total:
        return

    t0 = time.time()
    done = 0
    for i in range(0, total, args.batch):
        chunk = rows[i: i + args.batch]
        try:
            pred.predict(chunk, glyphs, limit=args.batch)
        except Exception as e:
            print(f"  ! {chunk[0]['ziid']} 批次失败：{type(e).__name__}: {e}", flush=True)
        done += len(chunk)
        el = time.time() - t0
        rate = done / max(el, 0.01)
        eta = (total - done) / max(rate, 1e-6) / 60
        if i % (args.batch * 10) == 0 or done == total:
            print(f"{done:,}/{total:,}  {rate:.1f} 条/s  剩 {eta:.1f} 分  "
                  f"缓存 {pred.cached:,}", flush=True)

    print(f"完成：{done:,} 条 / {time.time() - t0:.0f}s，缓存 {pred.cached:,}", flush=True)
    if pred._load_errors:
        print("模型错误：", pred._load_errors, flush=True)


if __name__ == "__main__":
    main()
