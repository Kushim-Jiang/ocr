"""取 yedict-data 的雪碧图：U/W 字形、旧《中华字海》Z 页位书影。

- U/W：`yedict-data/sprites_u|w/manifest.ndjson` + `sheets/<sh>.png`
- Z0–ZH：`open-data/zh1.0/sprites/manifest.ndjson`（缺失回退 zh1.1）
- ZI/ZJ 不在这里：它们是《汉字海》新条目，直接用 PDF 切图 `/glyph/`。
"""
from __future__ import annotations

import io
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = DATA / "sprites"
YEDICT = Path(os.environ.get("YEDICT_DATA_DIR") or r"D:\AtomGit\yedict-data")
OPEN_DATA = Path(os.environ.get("YEDICT_OPEN_DATA_DIR") or r"D:\AtomGit\open-data")


class SpriteStore:
    def __init__(self):
        self._manifests: dict[str, dict[str, dict]] = {}
        self._sheets: OrderedDict[Path, Image.Image] = OrderedDict()
        self._sheet_times: dict[Path, float] = {}
        self._sheet_cap = 6
        self._lock = threading.Lock()
        self._sources = {
            "U": ("yedict", YEDICT / "sprites_u"),
            "W": ("yedict", YEDICT / "sprites_w"),
            "P": ("yedict", YEDICT / "sprites_p"),
            "T": ("yedict", YEDICT / "sprites_t"),
            "V": ("yedict", YEDICT / "sprites_v"),
            "N": ("yedict", YEDICT / "sprites_n"),
            "Z": ("open", OPEN_DATA / "zh1.0" / "sprites"),
        }

    def _manifest(self, kind: str) -> dict[str, dict]:
        if kind in self._manifests:
            return self._manifests[kind]
        table: dict[str, dict] = {}
        if kind == "Z":
            candidates = [
                OPEN_DATA / "zh1.0" / "sprites" / "manifest.ndjson",
                OPEN_DATA / "zh1.1" / "sprites" / "manifest.ndjson",
                YEDICT / "sprites_z" / "zh10" / "manifest.ndjson",
            ]
            for p in candidates:
                if not p.exists():
                    continue
                with p.open(encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        key = str(r.get("k") or r.get("id") or "").upper()
                        if key and key not in table:
                            table[key] = r
                if table:
                    break
        else:
            base = self._sources[kind][1]
            path = base / "manifest.ndjson"
            if path.exists():
                with path.open(encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        key = str(r.get("id") or r.get("k") or "").upper()
                        if key and key not in table:
                            table[key] = r
        self._manifests[kind] = table
        return table

    def _base(self, kind: str) -> Path:
        return self._sources[kind][1]

    def _sheet(self, path: Path) -> Image.Image | None:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        hit = self._sheets.get(path)
        if hit is not None and self._sheet_times.get(path) == mtime:
            self._sheets.move_to_end(path)
            return hit
        try:
            im = Image.open(path).convert("L")
            im.load()
        except Exception:
            return None
        self._sheets[path] = im
        self._sheet_times[path] = mtime
        while len(self._sheets) > self._sheet_cap:
            old, _ = self._sheets.popitem(last=False)
            self._sheet_times.pop(old, None)
        return im

    @staticmethod
    def _square(im: Image.Image, size: int = 200, margin: float = 0.10) -> Image.Image:
        a = np.asarray(im)
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        if float(np.median(border)) < 127:
            im = ImageOps.invert(im)
        a = np.asarray(im)
        ys, xs = np.where(a < 200)
        if len(xs) >= 3:
            im = im.crop((int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)))
        inner = max(1, int(round(size * (1 - 2 * margin))))
        im.thumbnail((inner, inner), Image.Resampling.LANCZOS)
        out = Image.new("L", (size, size), 255)
        out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        return out

    def png(self, ziid: str, size: int = 200) -> bytes | None:
        ziid = (ziid or "").strip().upper()
        if len(ziid) != 6 or ziid[:2] in ("ZI", "ZJ"):
            return None
        kind = ziid[0]
        if kind not in self._sources:
            return None
        out_path = CACHE / ziid[:2] / f"{ziid}.png"
        with self._lock:
            rec = self._manifest(kind).get(ziid)
            if not rec:
                return None
            sheet = self._sources[kind][1] / "sheets" / str(rec.get("sh") or "")
            # 书影更新后让磁盘缓存失效：源 sheet 比缓存新就重切。
            if out_path.exists():
                try:
                    if out_path.stat().st_mtime >= sheet.stat().st_mtime:
                        return out_path.read_bytes()
                except OSError:
                    pass
            im = self._sheet(sheet)
        if im is None:
            return None
        try:
            x, y = int(rec["x"]), int(rec["y"])
            w, h = int(rec.get("w") or 128), int(rec.get("h") or 128)
            crop = im.crop((x, y, x + w, y + h))
        except Exception:
            return None
        im = self._square(crop, size=size)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        im.save(buf, "PNG", optimize=True)
        body = buf.getvalue()
        tmp = out_path.with_suffix(".tmp")
        try:
            tmp.write_bytes(body)
            tmp.replace(out_path)
        except OSError:
            pass
        return body
