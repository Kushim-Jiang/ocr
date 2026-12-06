"""《汉字海》条目数据与标注存储。

条目来自 yedict-data 仓库 `_zihai/hh/ZI.ndjson` / `ZJ.ndjson`：
102,434 条正文条目，编号 1–102434，ZI0000–ZJ9021。每条带 PDF 页、字头框、
部首、笔画、Unicode 码位（OCR 识别到的才有）。

本模块只做只读索引 + 本地标注落盘，不改数据仓库。
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ANN = DATA / "annotations.ndjson"


def _hh_dir() -> Path:
    env = os.environ.get("HANZIHAI_HH_DIR")
    if env:
        return Path(env)
    # 同机默认位置；换机器用环境变量或 --hh-dir。
    return Path(r"D:\AtomGit\yedict-data\_zihai\hh")


class EntryStore:
    def __init__(self, hh_dir: Path | None = None):
        self.hh_dir = hh_dir or _hh_dir()
        self.entries: list[dict] = []
        self.by_ziid: dict[str, dict] = {}
        self.annotations: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.load()

    # ---------------------------------------------------------------- load
    def load(self) -> None:
        rows: list[dict] = []
        for name, group in (("ZI.ndjson", "I"), ("ZJ.ndjson", "J")):
            path = self.hh_dir / name
            if not path.exists():
                raise SystemExit(f"找不到 {path}；用 --hh-dir 指定汉字海数据目录")
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    r["group"] = group
                    rows.append(r)
        rows.sort(key=lambda r: int(r["entry"]))
        for i, r in enumerate(rows):
            r["index"] = i
            r["ziid"] = str(r["ziid"]).upper()
            r["code"] = (r.get("code") or "").strip().upper()
            r["radical"] = r.get("radical") or ""
            r["strokes"] = int(r.get("strokes") or 0)
            r["page"] = int(r["page"])
            r["entry"] = int(r["entry"])
            r["seq"] = int(r.get("seq") or 0)
            r["col"] = int(r.get("col") or 0)
            r["x"] = int(r["x"])
            r["y"] = int(r["y"])
            r["w"] = int(r["w"])
            r["h"] = int(r["h"])
        self.entries = rows
        self.by_ziid = {r["ziid"]: r for r in rows}
        self.load_annotations()

    def load_annotations(self) -> None:
        ann: dict[str, dict] = {}
        if ANN.exists():
            for line in ANN.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                z = str(row.get("ziid") or "").upper()
                if z in self.by_ziid:
                    ann[z] = row
        self.annotations = ann

    # ---------------------------------------------------------------- query
    def filtered(self, q: str = "", filt: str = "all") -> list[dict]:
        q = (q or "").strip()
        qu = q.upper()
        rows = self.entries

        if filt == "annotated":
            # 只算逐条标注；GHZH 总表是辅助，不算「已标」。
            rows = [r for r in rows if self.is_single(r["ziid"])]
        elif filt == "todo":
            rows = [r for r in rows if not self.is_single(r["ziid"])]
        elif filt == "ghzh":
            rows = [r for r in rows if self.is_ghzh(r["ziid"])]
        elif filt == "coded":
            rows = [r for r in rows if r["code"]]
        elif filt == "uncoded":
            rows = [r for r in rows if not r["code"]]
        elif filt in ("I", "J"):
            rows = [r for r in rows if r["group"] == filt]

        if not q:
            return rows

        # 纯数字：优先书内条目号，其次页码
        if qu.isdigit():
            n = int(qu)
            by_entry = [r for r in rows if r["entry"] == n]
            if by_entry:
                return by_entry
            return [r for r in rows if r["page"] == n]

        if qu.startswith("U+"):
            qu = qu[2:]
        hits = []
        for r in rows:
            if (
                qu in r["ziid"]
                or (r["code"] and qu in r["code"])
                or (r["radical"] and q in r["radical"])
                or qu in str(r["entry"])
                or (r["page"] and qu == str(r["page"]))
            ):
                hits.append(r)
        # 精确的 ZIID / 码位放最前
        hits.sort(key=lambda r: (
            0 if r["ziid"] == qu else 1,
            0 if r["code"] == qu else 1,
            r["entry"],
        ))
        return hits

    def locate(self, q: str) -> int | None:
        q = (q or "").strip()
        if not q:
            return None
        qu = q.upper()
        if qu.isdigit():
            n = int(qu)
            if 1 <= n <= len(self.entries):
                return self.entries[n - 1]["index"]
        if qu.startswith("U+"):
            qu = qu[2:]
        for r in self.entries:
            if r["ziid"] == qu or (r["code"] and r["code"] == qu):
                return r["index"]
        return None

    # ---------------------------------------------------------------- annotations
    def is_single(self, ziid: str) -> bool:
        row = self.annotations.get(ziid) or {}
        return bool(row) and row.get("source") != "ghzh"

    def is_ghzh(self, ziid: str) -> bool:
        row = self.annotations.get(ziid) or {}
        return bool(row) and row.get("source") == "ghzh"

    def save_annotation(self, ziid: str, ids: str, extra: dict | None = None) -> dict | None:
        z = (ziid or "").strip().upper()
        entry = self.by_ziid.get(z)
        if entry is None:
            return None
        if not ids:
            with self._lock:
                self.annotations.pop(z, None)
                self._write_annotations()
            return None
        import datetime as dt

        row = {
            "ziid": z,
            "entry": entry["entry"],
            "page": entry["page"],
            "ids": ids,
            "saved_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if extra:
            row.update(extra)
        with self._lock:
            self.annotations[z] = row
            # 追加即可：启动时按 ziid 后写覆盖前写。别为一条标注重写 2 万多行。
            DATA.mkdir(parents=True, exist_ok=True)
            with ANN.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def _write_annotations(self) -> None:
        DATA.mkdir(parents=True, exist_ok=True)
        order = {r["ziid"]: r["entry"] for r in self.entries}
        rows = sorted(self.annotations.values(), key=lambda r: order.get(r["ziid"], 10**9))
        tmp = ANN.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        tmp.replace(ANN)

    # ---------------------------------------------------------------- serialization
    def stats(self) -> dict:
        total = len(self.entries)
        single = sum(1 for z in self.annotations if self.is_single(z))
        ghzh = sum(1 for z in self.annotations if self.is_ghzh(z))
        coded = sum(1 for r in self.entries if r["code"])
        return {
            "total": total,
            "annotated": single,
            "ghzh": ghzh,
            "todo": total - single,
            "coded": coded,
            "uncoded": total - coded,
            "group_i": sum(1 for r in self.entries if r["group"] == "I"),
            "group_j": sum(1 for r in self.entries if r["group"] == "J"),
            "pages": len({r["page"] for r in self.entries}),
        }

    @staticmethod
    def row(r: dict, pred: dict | None, ann: dict | None) -> dict:
        p = pred or {}
        single = ann if (ann and ann.get("source") != "ghzh") else None
        aux = ann if (ann and ann.get("source") == "ghzh") else None
        return {
            "ziid": r["ziid"],
            "entry": r["entry"],
            "group": r["group"],
            "page": r["page"],
            "seq": r["seq"],
            "col": r["col"],
            "radical": r["radical"],
            "strokes": r["strokes"],
            "code": r["code"],
            "ours": p.get("ours") or [],
            "gs": p.get("gs") or [],
            "predicted": bool(p),
            "annotation": single,
            "ghzh": aux,
        }
