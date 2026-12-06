# -*- coding: utf-8 -*-
"""按最新覆盖表重链某个/某些条目，刷新 links.ndjson 与 goto 预览。"""
import sys
from pathlib import Path

sys.path.insert(0, r"D:\Github\ocr\hanzihai")
from data import EntryStore
from linker import Linker

ziids = sys.argv[1:] or ["ZI0E95"]
store = EntryStore()
L = Linker()
L.load()
for z in ziids:
    row = store.by_ziid.get(z)
    if not row:
        print("!! 没有条目", z)
        continue
    ann = store.annotations.get(z) or {}
    ids = ann.get("ids") or ""
    r = L.link(z, ids, entry=row.get("entry") or 0, code=row.get("code") or "",
               source=ann.get("source") or "")
    print(z, "→ target", (r.get("target") or {}).get("ziid"), "| z_sources", r.get("z_sources"))
