"""给已有的 Hanzihai 标注批量准备 goto 预览。

    python hanzihai/link.py                 # 所有已标注条目
    python hanzihai/link.py --limit 100
    python hanzihai/link.py --offline       # 不请求 ids.zi.tools，只按原串匹配

输出（都在 hanzihai/data/goto/，不改 yedict-data）：
    goto_hz.ndjson    {"s":"ZI0000","d":"U04E00"}
    goto_z.ndjson     {"s":"Z00101","d":"ZI0000"}
    report.tsv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import EntryStore
from linker import Linker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hh-dir", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    store = EntryStore(Path(args.hh_dir) if args.hh_dir else None)
    linker = Linker()
    rows = [store.by_ziid[z] for z in store.annotations if z in store.by_ziid]
    rows.sort(key=lambda r: r["entry"])
    if args.limit:
        rows = rows[: args.limit]
    print(f"已标注 {len(rows):,} 条，建索引…", flush=True)
    linker.load()
    ok = 0
    for i, entry in enumerate(rows, 1):
        ann = store.annotations[entry["ziid"]]
        try:
            linker.link(entry["ziid"], ann.get("ids") or "", entry=entry["entry"],
                        code=entry.get("code") or "", offline=args.offline,
                        persist=False, generate=False)
            ok += 1
        except Exception as e:
            print(f"  ! {entry['ziid']}: {type(e).__name__}: {e}", flush=True)
        if i % 50 == 0 or i == len(rows):
            print(f"{i:,}/{len(rows):,}", flush=True)
    linker._save_links()
    counts = linker.generate()
    print(f"完成：{ok:,} 条；goto Hanzihai→U/W {counts['hz']:,} 条，"
          f"Z→Hanzihai {counts['z']:,} 条")
    print(f"-> {linker.data_dir / 'goto'}")


if __name__ == "__main__":
    main()
