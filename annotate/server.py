"""Local annotation server for missing-structure IDS (one or more groups).

Stdlib only (the repo's venv has torch but no web framework):

    .venv\\Scripts\\python.exe annotate\\server.py
    -> http://127.0.0.1:8765

GET  /                     the UI
GET  /api/items            items + model top-5 + saved annotations + project info
POST /api/annotate         {"ziid": "...", "ids": "..."}   ("" deletes)
GET  /api/export.tsv       annotated rows, tab-separated (UTF-8 BOM for Excel)
GET  /glyphs/<ziid>.png    the glyph crop

Annotations live in annotate/data/annotations.ndjson, one row per ziid.
The worklist (annotate/data/items.json) can cover several groups (T+P, N, ...);
annotate/data/project.json carries its label so the page/export name follow it.
The ids are only checked for IDS syntax (idsparser); a warning is returned but
the row is still saved, because the annotator may know better.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, unquote

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UI = ROOT / "ui"
ANN = DATA / "annotations.ndjson"
PROJ = DATA / "project.json"
LVC = DATA / "lv_cache.json"

try:
    from idsparser.parser import parse_expr
except Exception:  # pragma: no cover - the parser is only a soft check
    parse_expr = None

_lock = threading.Lock()
_items: list[dict] = []
_predictions: dict = {}
_annotations: dict[str, dict] = {}
_meta: dict = {}
_project: dict = {}
_lv: dict = {}

IDCS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿㇯"


def lv1(text: str) -> str:
    """ids.zi.tools 的 lv1 写法（子结构折成整字）；没缓存/取不到就返回原串。"""
    if not text:
        return text
    hit = _lv.get(text) or {}
    return hit.get("lv1") or text


def lv2(text: str) -> str:
    if not text:
        return text
    hit = _lv.get(text) or {}
    return hit.get("lv2") or lv1(text)


def same_lv(a: str, b: str) -> bool:
    """两条 IDS 在 lv1/lv2 上是否同一个东西。"""
    if not a or not b:
        return False
    return a == b or lv1(a) == lv1(b) or lv2(a) == lv2(b)


def structural(text: str) -> bool:
    return any(ch in IDCS for ch in (text or ""))


def cands(raw: list) -> list[dict]:
    """候选串 → [{ids, lv1, lv2, lv1_changed}]，lv 只在与原串不同时才带。"""
    out: list[dict] = []
    seen: set[str] = set()
    for s in raw or []:
        if not s or s in seen:
            continue
        seen.add(s)
        a, b = lv1(s), lv2(s)
        row = {"ids": s}
        if a != s:
            row["lv1"] = a
        if b != s and b != a:
            row["lv2"] = b
        out.append(row)
    return out


def compare(pred: dict) -> tuple[bool, str, str]:
    """(agree, agree_kind, proposal) —— lv1/lv2 等价也算一致；只有一边有预测时直接给提案。"""
    ours, gs = pred.get("ours") or [], pred.get("gs") or []
    o = ours[0] if ours else ""
    g = gs[0] if gs else ""
    if not o:
        return False, "", ""
    if not g:
        # 单模型模式（这批只跑咱的模型）：没有第二意见，top-1 直接当提案
        return False, "single", o
    if o == g:
        return True, "exact", o
    if lv1(o) == lv1(g) or lv2(o) == lv2(g):
        # 两边只是详略不同：预填「更像结构式」的那条，单字/整字才退回 lv1
        for cand in (o, g):
            if structural(cand):
                return True, "lv1", cand
        return True, "lv1", lv1(o)
    return False, "", ""


def load() -> None:
    global _items, _predictions, _annotations, _meta, _project, _lv
    _items = json.loads((DATA / "items.json").read_text(encoding="utf-8"))
    _project = json.loads(PROJ.read_text(encoding="utf-8")) if PROJ.exists() else {}
    if (DATA / "predictions.json").exists():
        _predictions = json.loads((DATA / "predictions.json").read_text(encoding="utf-8"))
    else:
        _predictions = {"items": {}, "models": {}, "generated_at": ""}
    _meta = _predictions.get("models") or {}
    # 单模型批次（只跑了咱的模型）：别在顶栏挂一个没参与的 GlyphStudio
    if not any(((r or {}).get("gs") or []) for r in (_predictions.get("items") or {}).values()):
        _meta = {k: v for k, v in _meta.items() if k != "gs"}
    _lv = json.loads(LVC.read_text(encoding="utf-8")) if LVC.exists() else {}
    _annotations = {}
    if ANN.exists():
        for line in ANN.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row.setdefault("lv1", lv1(row.get("ids") or ""))
                _annotations[row["ziid"]] = row


def save_annotations() -> None:
    order = {it["ziid"]: it["index"] for it in _items}
    rows = sorted(_annotations.values(), key=lambda r: order.get(r["ziid"], 10**9))
    tmp = ANN.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(ANN)


def row_for(it: dict) -> dict:
    z = it["ziid"]
    pred = (_predictions.get("items") or {}).get(z) or {}
    agree, kind, proposal = compare(pred)
    ours_raw = pred.get("ours") or []
    return {
        **it,
        "ours": cands(ours_raw),
        "gs": cands(pred.get("gs")),
        "agree": agree,
        "agree_kind": kind,
        "agree_lv1": lv1(ours_raw[0]) if (agree and ours_raw) else "",
        "proposal": proposal,
        "annotation": _annotations.get(z),
    }


def stats() -> dict:
    kinds = [compare((_predictions.get("items") or {}).get(it["ziid"]) or {})[1] for it in _items]
    agree = sum(1 for k in kinds if k in ("exact", "lv1"))
    return {
        "total": len(_items),
        "annotated": len(_annotations),
        "agree": agree,
        "agree_exact": sum(1 for k in kinds if k == "exact"),
        "agree_lv1": sum(1 for k in kinds if k == "lv1"),
        "single": sum(1 for k in kinds if k == "single"),
        "generated_at": _predictions.get("generated_at") or "",
        "models": _meta,
        "project": _project,
    }


def source_of(ids: str, ours: list[str], gs: list[str]) -> str:
    """Which model(s) proposed this string (any rank), else manual.

    先按原串比，再按 lv1/lv2 比：手选的是「同一个字的另一种详略写法」时也算模型提过。
    """
    if not ids:
        return "manual"
    in_o = ids in ours or any(same_lv(ids, c) for c in ours)
    in_g = ids in gs or any(same_lv(ids, c) for c in gs)
    if in_o and in_g:
        return "both"
    if in_o:
        return "ours"
    if in_g:
        return "gs"
    return "manual"


class Handler(BaseHTTPRequestHandler):
    server_version = "IdsAnnotator/1.1"

    def log_message(self, fmt, *args):
        return

    # ---------- helpers ----------
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, ctype: str, cache: str = "no-store"):
        if not path.is_file():
            self._notfound()
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _notfound(self):
        self._json({"ok": False, "error": "not found"}, 404)

    def _safe(self, base: Path, rel: str) -> Path | None:
        p = (base / rel).resolve()
        try:
            p.relative_to(base.resolve())
        except ValueError:
            return None
        return p

    def _body_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 1_000_000:
            return None
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return None

    # ---------- routes ----------
    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            self._file(UI / "index.html", "text/html; charset=utf-8")
            return
        if path.startswith("/ui/"):
            p = self._safe(UI, path[4:])
            if p is None:
                self._notfound()
                return
            ctype = "application/javascript; charset=utf-8" if p.suffix == ".js" else \
                "text/css; charset=utf-8" if p.suffix == ".css" else "application/octet-stream"
            self._file(p, ctype)
            return
        if path.startswith("/fonts/"):
            p = self._safe(DATA / "fonts", path[len("/fonts/"):])
            if p is None:
                self._notfound()
                return
            ctype = "text/css; charset=utf-8" if p.suffix == ".css" else "font/woff"
            self._file(p, ctype, "max-age=3600")
            return
        if path.startswith("/glyphs/"):
            p = self._safe(DATA / "glyphs", path[len("/glyphs/"):])
            if p is None:
                self._notfound()
                return
            self._file(p, "image/png", "max-age=3600")
            return
        if path == "/api/items":
            items = [row_for(it) for it in _items]
            self._json({"ok": True, **stats(), "items": items})
            return
        if path == "/api/export.tsv":
            self._export()
            return
        self._notfound()

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/annotate":
            self._notfound()
            return
        body = self._body_json()
        if not isinstance(body, dict):
            self._json({"ok": False, "error": "bad json"}, 400)
            return
        ziid = str(body.get("ziid") or "").strip().upper()
        ids = str(body.get("ids") or "").strip()
        item = next((it for it in _items if it["ziid"] == ziid), None)
        if item is None:
            self._json({"ok": False, "error": "unknown ziid"}, 400)
            return
        pred = (_predictions.get("items") or {}).get(ziid) or {}
        ours, gs = pred.get("ours") or [], pred.get("gs") or []
        warning = ""
        with _lock:
            if not ids:
                _annotations.pop(ziid, None)
                save_annotations()
                self._json({"ok": True, "deleted": True, "stats": stats()})
                return
            if parse_expr is not None:
                try:
                    parse_expr(ids)
                except Exception as e:
                    warning = f"IDS 语法检查未通过：{e}"
            row = {
                "ziid": ziid,
                "ids": ids,
                "lv1": lv1(ids),
                "source": source_of(ids, ours, gs),
                "ours_top1": ours[0] if ours else "",
                "gs_top1": gs[0] if gs else "",
                "saved_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            _annotations[ziid] = row
            save_annotations()
        self._json({"ok": True, "row": row, "warning": warning, "stats": stats()})

    def _export(self):
        rows = sorted(_annotations.values(), key=lambda r: next(
            (it["index"] for it in _items if it["ziid"] == r["ziid"]), 10**9))
        lines = ["ziid\tids\tlv1\tsource\tours_top1\tgs_top1\tsaved_at"]
        for r in rows:
            lines.append("\t".join(str(r.get(k, "")) for k in
                                   ("ziid", "ids", "lv1", "source", "ours_top1", "gs_top1", "saved_at")))
        body = ("\ufeff" + "\n".join(lines) + "\n").encode("utf-8")
        prefix = "".join(_project.get("groups") or ["N"]).lower() or "ids"
        name = f"{prefix}_ids_annotations_" + dt.datetime.now().strftime("%Y%m%d") + ".tsv"
        self.send_response(200)
        self.send_header("Content-Type", "text/tab-separated-values; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    load()
    if not _items:
        raise SystemExit("data/items.json is empty — run annotate/build_items.py first")
    if not (_predictions.get("items") or {}):
        print("! predictions.json missing/empty — run annotate/predict.py first", flush=True)

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    label = _project.get("label") or "IDS"
    print(f"{label} IDS annotator: {len(_items)} items, {len(_annotations)} annotated", flush=True)
    print(f"http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
