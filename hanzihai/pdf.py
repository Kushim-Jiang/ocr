"""从《汉字海》扫描 PDF 里按条目坐标切字头图。

不预生成 10 万张图：按需切、页面图 LRU 缓存、切好的小图落盘缓存。
坐标来自 `_zihai/hh/ZI.ndjson` / `ZJ.ndjson`，是 PDF 内嵌扫描图的像素坐标。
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
GLYPHS = DATA / "glyphs"


def _pdf_path() -> Path:
    env = os.environ.get("HANZIHAI_PDF")
    if env:
        return Path(env)
    return Path(r"D:\Softwares\qq\document\汉字海.pdf")


class GlyphStore:
    def __init__(self, pdf_path: Path | None = None, page_cache: int = 6):
        self.pdf_path = pdf_path or _pdf_path()
        self.page_cache = page_cache
        self._pages: OrderedDict[int, Image.Image] = OrderedDict()
        self._lock = threading.Lock()
        self._doc = None
        self._fitz = None
        self._bbox_overrides = {}
        self._bbox_overrides_mtime = 0.0
        self._reload_overrides()
        if self.pdf_path.exists():
            import fitz  # PyMuPDF

            self._fitz = fitz
            self._doc = fitz.open(str(self.pdf_path))

    def _reload_overrides(self) -> None:
        """bbox_overrides.json 改了就重读（按 mtime），改完框不用重启服务。"""
        ov = ROOT / "bbox_overrides.json"
        try:
            mtime = ov.stat().st_mtime
        except OSError:
            return
        if mtime == self._bbox_overrides_mtime:
            return
        try:
            self._bbox_overrides = json.loads(ov.read_text(encoding="utf-8-sig"))
            self._bbox_overrides_mtime = mtime
        except Exception:
            pass

    @property
    def available(self) -> bool:
        return self._doc is not None

    # ---------------------------------------------------------------- page image
    def page_image(self, pno: int) -> Image.Image | None:
        if self._doc is None:
            return None
        with self._lock:
            hit = self._pages.get(pno)
            if hit is not None:
                self._pages.move_to_end(pno)
                return hit.copy()
            try:
                page = self._doc[pno - 1]
                images = page.get_images(full=True)
                if not images:
                    return None
                info = self._doc.extract_image(images[0][0])
                im = Image.open(io.BytesIO(info["image"])).convert("L")
                im.load()
            except Exception:
                return None
            self._pages[pno] = im
            while len(self._pages) > self.page_cache:
                self._pages.popitem(last=False)
            return im.copy()

    # ---------------------------------------------------------------- crop
    def raw_crop(self, entry: dict) -> Image.Image | None:
        im = self.page_image(entry["page"])
        if im is None:
            return None
        self._reload_overrides()
        ov = self._bbox_overrides.get(entry["ziid"]) or {}
        x = int(ov.get("x", entry["x"]))
        y = int(ov.get("y", entry["y"]))
        w = max(1, int(ov.get("w", entry["w"])))
        h = max(1, int(ov.get("h", entry["h"])))
        pad = max(3, int(round(max(w, h) * 0.035)))
        box = (
            max(0, x - pad),
            max(0, y - pad),
            min(im.width, x + w + pad),
            min(im.height, y + h + pad),
        )
        crop = im.crop(box)
        if crop.width < 2 or crop.height < 2:
            return None
        return crop

    @staticmethod
    def _ink_on_white(im: Image.Image) -> Image.Image:
        """统一成白底黑字；扫描页有的页是反相（黑底白字）。"""
        a = np.asarray(im.convert("L"))
        if a.size == 0:
            return im
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        if float(np.median(border)) < 127:
            im = ImageOps.invert(im)
        return im

    @staticmethod
    def _trim_and_square(im: Image.Image, size: int = 200, margin: float = 0.10) -> Image.Image:
        a = np.asarray(im)
        ys, xs = np.where(a < 200)
        if len(xs) >= 3:
            im = im.crop((int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)))
        inner = max(1, int(round(size * (1 - 2 * margin))))
        im.thumbnail((inner, inner), Image.Resampling.LANCZOS)
        out = Image.new("L", (size, size), 255)
        out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        return out

    def display(self, entry: dict, size: int = 200) -> Image.Image | None:
        crop = self.raw_crop(entry)
        if crop is None:
            return None
        return self._trim_and_square(self._ink_on_white(crop), size=size)

    def model_image(self, entry: dict) -> Image.Image | None:
        """给模型用的干净字头（未缩放），predictor 再做 canonicalize。"""
        crop = self.raw_crop(entry)
        if crop is None:
            return None
        return self._ink_on_white(crop)

    def png(self, entry: dict, size: int = 200) -> bytes | None:
        """优先读磁盘缓存，没有再切图并以原子写回。"""
        z = entry["ziid"]
        path = GLYPHS / z[:2] / f"{z}.png"
        if path.exists():
            return path.read_bytes()
        im = self.display(entry, size=size)
        if im is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        im.save(buf, "PNG", optimize=True)
        body = buf.getvalue()
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_bytes(body)
            tmp.replace(path)
        except OSError:
            pass
        return body
