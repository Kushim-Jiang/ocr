"""汉字海 · IDS 工作台（本地服务）。

    python hanzihai/server.py            # http://127.0.0.1:8766

GET  /                         前端
GET  /glyph/<ZIID>.png         字头切图（按需从 PDF 裁，带磁盘缓存）
GET  /api/bootstrap            统计 + 模型状态
GET  /api/items?offset=&limit=&q=&filter=
GET  /api/locate?q=            条目号 / ZIID / 码位 → 索引
POST /api/predict              {"ziids": [...]} 跑两个模型，返回候选
POST /api/annotate             {"ziid": "...", "ids": "..."}（空串=清除）
GET  /api/export.tsv           导出标注
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from data import EntryStore
from linker import Linker, _local_lv
from pdf import GlyphStore
from predictor import Predictor
from sprites import SpriteStore

ROOT = Path(__file__).resolve().parent
UI = ROOT / "ui"
DATA = ROOT / "data"

_store: EntryStore
_glyphs: GlyphStore
_pred: Predictor
_linker: Linker
_sprites: SpriteStore
_warmup_error = ""
TNP_CANDIDATES = DATA / "tnp_candidates.json"
TNP_REVIEW = DATA / "tnp_review.ndjson"
_link_q: "queue.Queue[dict]" = queue.Queue()
_link_pending: set[str] = set()
_link_pending_lock = threading.Lock()

try:
    from idsparser.parser import parse_expr
except Exception:  # pragma: no cover
    parse_expr = None


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _source_of(ids: str, ours: list[str], gs: list[str]) -> str:
    in_o = ids in ours
    in_g = ids in gs
    if in_o and in_g:
        return "both"
    if in_o:
        return "ours"
    if in_g:
        return "gs"
    return "manual"


def _lv1_of(s: str) -> str:
    """top-1 的 lv1：有服务端缓存就用缓存（ids.zi.tools 口径），否则退回本地折叠。

    本地折叠只把「子结构」折成整字，整条表达式折不动的就停在原样；服务端会把整条
    折成单字（lv2 口径）。两条 top-1 是同一个字的不同拆法深度时，本地折叠会一个折、
    一个不折，比出来就不相等 —— 所以优先用缓存里的服务端结果。
    """
    if not s:
        return ""
    _linker.refresh_lv()
    hit = _linker.lv_cache.get(s)
    if hit and hit.get("lv1"):
        return hit["lv1"]
    return _local_lv(s).get("lv1") or ""


# ──── 「同一个字、拆法深度不同」的兜底：把两侧都展开到最细再比 ────
_STRUCT = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻〾⿼⿽⿾⿿")
_IDS_OF: dict[str, str] = {}
_IDS_OF_READY = False


def _first_expr(ids: str) -> str:
    """取 ids 的第一个表达式，并去掉括号里的来源标记（(G,J) 这类，内部还带逗号）。"""
    depth = 0
    buf = []
    for ch in ids or "":
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            break
        elif depth == 0:
            buf.append(ch)
    return "".join(buf).replace(" ", "").strip()


def _build_ids_of() -> None:
    """字形 → 它自己的 ids（取 U/W 记录里第一个表达式，去掉 (G,J) 之类标记）。

    直接读 char/U*.ndjson、char/W*.ndjson，不依赖 linker 加载进度：启动时后台线程
    先跑这个，属性行到了就能用，避免「刚启动那几十秒展开兜底不生效」。
    """
    global _IDS_OF_READY
    if _IDS_OF_READY:
        return
    repo = getattr(_linker, "repo", None) or Path(r"D:\AtomGit\yedict-data")
    for group in ("U", "W"):
        for path in sorted((repo / "char").glob(f"{group}*.ndjson")):
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    ch = (r.get("z") or "").strip()
                    ids = (r.get("i") or "").strip()
                    if len(ch) != 1 or not ids:
                        continue
                    first = _first_expr(ids)
                    # 笔画程序 / 通配符 / 变体标记的写法不做展开，避免把噪声当结构
                    if any(t in first for t in ("#", "{", "}", "?", "⬚", "〾", "[")):
                        continue
                    if first and first != ch and ch not in _IDS_OF:
                        _IDS_OF[ch] = first
    _IDS_OF_READY = True


def _expand(s: str, _seen: frozenset = frozenset(), _limit: int = 400) -> str:
    """把部件字符一路换成它自己的 ids（展开到最细，带防环），结构符原样保留。

    必须展开到「不再变」为止：按层数限制会让两侧落点不同（一侧先折过一层），
    比出来还是不相等。
    """
    _build_ids_of()
    if len(s or "") > _limit:
        return s
    out = []
    for ch in s or "":
        sub = _IDS_OF.get(ch) if ch not in _STRUCT and ch not in "[]()" else None
        if sub and ch not in _seen:
            out.append(_expand(sub, _seen | {ch}, _limit))
        else:
            out.append(ch)
    return "".join(out)


def _row(r: dict) -> dict:
    row = _store.row(r, _pred.get(r["ziid"]), _store.annotations.get(r["ziid"]))
    row["link"] = _linker.links.get(r["ziid"]) if (row["annotation"] or row["ghzh"]) else None
    # 两模型 top-1 的 lv1（结构折叠后）也用于自动填入
    try:
        ours = (row.get("ours") or [""])[0]
        gs = (row.get("gs") or [""])[0]
        row["ours_lv1"] = _lv1_of(ours)
        row["gs_lv1"] = _lv1_of(gs)
        # 两侧 lv1 不等，但「展开到最细」后一样 → 还是同一个字（如 ⿰屖刂 vs ⿰⿸尸辛刂）
        if ours and gs and row["ours_lv1"] != row["gs_lv1"]:
            eo, eg = _expand(ours), _expand(gs)
            if eo and eo == eg:
                row["ours_lv1"] = row["gs_lv1"] = eo
                row["lv1_by_expand"] = True
    except Exception:
        row["ours_lv1"] = row["gs_lv1"] = ""
    return row


def _stats_payload() -> dict:
    return {
        **_store.stats(),
        "predicted": _pred.cached,
        "models": _pred.info(),
        "links": _linker.counts(),
    }


def _read_ndjson(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _tnp_payload(filter_: str = "recommended") -> dict:
    try:
        all_rows = json.loads(TNP_CANDIDATES.read_text(encoding="utf-8"))
    except Exception:
        all_rows = []
    decisions = {}
    for r in _read_ndjson(TNP_REVIEW):
        decisions[(r.get("source"), r.get("ziid"))] = r.get("decision")
    for r in all_rows:
        r["decision"] = decisions.get((r["source"], r["ziid"]), "")
    rows = all_rows
    if filter_ == "recommended":
        rows = [r for r in all_rows if r["confidence"] == "single" and not r["existing_redirect"]]
    elif filter_ == "single":
        rows = [r for r in all_rows if r["confidence"] == "single"]
    elif filter_ == "pending":
        rows = [r for r in all_rows if not r["decision"]]
    elif filter_ == "approved":
        rows = [r for r in all_rows if r["decision"] == "approve"]
    elif filter_ == "rejected":
        rows = [r for r in all_rows if r["decision"] == "reject"]
    counts = {
        "all": len(all_rows),
        "recommended": sum(1 for r in all_rows if r["confidence"] == "single" and not r["existing_redirect"]),
        "single": sum(1 for r in all_rows if r["confidence"] == "single"),
        "approved": sum(1 for v in decisions.values() if v == "approve"),
        "rejected": sum(1 for v in decisions.values() if v == "reject"),
        "pending": sum(1 for r in all_rows if not r["decision"]),
    }
    return {"ok": True, "items": rows, "counts": counts, "filter": filter_}


def _goto_rows(z_limit: int = 5000) -> tuple[list[dict], list[dict], list[dict]]:
    hz_path = DATA / "goto" / "goto_hz.ndjson"
    z_path = DATA / "goto" / "goto_z.ndjson"
    ex_path = DATA / "goto" / "goto_extra.ndjson"
    if not hz_path.exists() or not z_path.exists():
        _linker.generate()
    return _read_ndjson(hz_path), _read_ndjson(z_path)[:z_limit], _read_ndjson(ex_path)


def _enqueue_link(ziid: str, ids: str, entry: int = 0, code: str = "", source: str = ""):
    with _link_pending_lock:
        _link_pending.add(ziid)
    _link_q.put({"ziid": ziid, "ids": ids, "entry": entry, "code": code, "source": source})


def _enqueue_unlink(ziid: str):
    with _link_pending_lock:
        _link_pending.add(ziid)
    _link_q.put({"ziid": ziid, "ids": ""})


def _link_worker():
    """保存后异步算 goto；队列空了再批量重写 goto 文件，不阻塞保存请求。"""
    while True:
        job = _link_q.get()
        z = job["ziid"]
        try:
            if job.get("ids"):
                _linker.link(z, job["ids"], entry=job.get("entry") or 0,
                             code=job.get("code") or "", source=job.get("source") or "",
                             persist=True, generate=False)
            else:
                with _linker.lock:
                    _linker.links.pop(z, None)
                    _linker._save_links()
        except Exception as e:  # pragma: no cover
            print(f"[link] {z} failed: {type(e).__name__}: {e}", flush=True)
        finally:
            with _link_pending_lock:
                _link_pending.discard(z)
            _link_q.task_done()
        # 队列空时统一重算一次 goto，避免每保存一条都重写 2 万行文件。
        if _link_q.empty():
            try:
                _linker.generate()
            except Exception as e:  # pragma: no cover
                print(f"[link] generate failed: {type(e).__name__}: {e}", flush=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "HanzihaiIDS/0.1"

    def log_message(self, fmt, *args):
        return

    # ---------------------------------------------------------------- helpers
    def _json(self, obj, code: int = 200):
        body = _json_bytes(obj)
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

    def _download(self, path: Path, ctype: str, name: str):
        if not path.is_file():
            self._notfound()
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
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
        if n <= 0 or n > 2_000_000:
            return None
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return None

    # ---------------------------------------------------------------- GET
    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._file(UI / "index.html", "text/html; charset=utf-8")
            return

        if path.startswith("/ui/"):
            p = self._safe(UI, path[4:])
            if p is None:
                self._notfound()
                return
            ctype = (
                "application/javascript; charset=utf-8" if p.suffix == ".js"
                else "text/css; charset=utf-8" if p.suffix == ".css"
                else "image/svg+xml" if p.suffix == ".svg"
                else "application/octet-stream"
            )
            self._file(p, ctype, "max-age=0")
            return

        if path.startswith("/sprite/"):
            z = path[len("/sprite/"):].split(".", 1)[0].upper()
            body = _sprites.png(z)
            if body is None:
                self._notfound()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/glyph/"):
            z = path[len("/glyph/"):].split(".", 1)[0].upper()
            entry = _store.by_ziid.get(z)
            if entry is None:
                self._notfound()
                return
            body = _glyphs.png(entry)
            if body is None:
                self._json({"ok": False, "error": "PDF 不可用或切图失败"}, 503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/bootstrap":
            self._json({
                "ok": True,
                "stats": _stats_payload(),
                "pdf": str(_glyphs.pdf_path),
                "pdf_available": _glyphs.available,
                "hh_dir": str(_store.hh_dir),
                "warmup_error": _warmup_error,
            })
            return

        if path == "/api/items":
            try:
                offset = max(0, int((qs.get("offset") or ["0"])[0]))
                limit = min(120, max(1, int((qs.get("limit") or ["48"])[0])))
            except ValueError:
                offset, limit = 0, 48
            q = (qs.get("q") or [""])[0]
            filt = (qs.get("filter") or ["all"])[0]
            rows = _store.filtered(q, filt)
            total = len(rows)
            offset = min(offset, max(0, total - 1)) if total else 0
            chunk = rows[offset: offset + limit]
            items = [_row(r) for r in chunk]
            pending = [r["ziid"] for r in chunk if _pred.get(r["ziid"]) is None]
            self._json({
                "ok": True,
                "items": items,
                "offset": offset,
                "limit": limit,
                "total": total,
                "stats": _stats_payload(),
                "pending": pending,
                "pdf_available": _glyphs.available,
            })
            return

        if path == "/api/locate":
            q = (qs.get("q") or [""])[0]
            idx = _store.locate(q)
            self._json({"ok": True, "index": idx, "q": q})
            return

        if path == "/tnp":
            self._file(UI / "tnp.html", "text/html; charset=utf-8")
            return

        if path == "/api/tnp":
            filt = (qs.get("filter") or ["recommended"])[0]
            self._json(_tnp_payload(filt))
            return

        if path.startswith("/api/link/"):
            z = path[len("/api/link/"):].strip().upper()
            with _link_pending_lock:
                pending = z in _link_pending
            self._json({
                "ok": True,
                "ziid": z,
                "pending": pending,
                "link": _linker.links.get(z),
            })
            return

        if path == "/api/goto":
            hz, z, extra = _goto_rows()
            self._json({
                "ok": True,
                "counts": _linker.counts(),
                "hz": hz,
                "z": z,
                "extra": extra,
                "report": str(DATA / "goto" / "report.tsv"),
                "note": "预览，不改 yedict-data；Z 页位冲突时逐条标注优先于 GHZH 总表。确认后把 goto_*.ndjson 合入 redirect/。",
            })
            return

        if path == "/api/goto/export":
            kind = (qs.get("kind") or ["hz"])[0].lower()
            name = "goto_z.ndjson" if kind == "z" else "goto_extra.ndjson" if kind == "extra" else "goto_hz.ndjson"
            p = DATA / "goto" / name
            if not p.exists():
                _linker.generate()
            self._download(p, "application/x-ndjson; charset=utf-8", name)
            return

        if path == "/api/export.tsv":
            self._export((qs.get("source") or ["single"])[0])
            return

        self._notfound()

    # ---------------------------------------------------------------- POST
    def do_POST(self):
        path = urlparse(self.path).path
        body = self._body_json()
        if not isinstance(body, dict):
            self._json({"ok": False, "error": "bad json"}, 400)
            return

        if path == "/api/predict":
            ziids = body.get("ziids") or []
            if not isinstance(ziids, list):
                self._json({"ok": False, "error": "ziids must be a list"}, 400)
                return
            if len(ziids) > 120:
                self._json({"ok": False, "error": "一次最多 120 条"}, 400)
                return
            rows = [_store.by_ziid.get(str(z).upper()) for z in ziids]
            rows = [r for r in rows if r is not None]
            try:
                result = _pred.predict(rows, _glyphs)
            except Exception as e:  # pragma: no cover
                self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
                return
            self._json({**result, "stats": _stats_payload()})
            return

        if path == "/api/lv1":
            ids = body.get("ids") or []
            if not isinstance(ids, list):
                ids = []
            out = {}
            for x in ids[:4]:
                x = str(x or "").strip()
                if not x:
                    continue
                try:
                    out[x] = _linker.fetch_lv(x).get("lv1") or ""
                except Exception:
                    out[x] = ""
            self._json({"ok": True, "lv1": out})
            return

        if path == "/api/tnp/decision":
            source = str(body.get("source") or "").strip().upper()
            ziid = str(body.get("ziid") or "").strip().upper()
            decision = str(body.get("decision") or "").strip().lower()
            if not source or not ziid or decision not in ("approve", "reject", "skip", ""):
                self._json({"ok": False, "error": "bad decision"}, 400)
                return
            row = {
                "source": source,
                "ziid": ziid,
                "decision": decision,
                "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            DATA.mkdir(parents=True, exist_ok=True)
            with TNP_REVIEW.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._json({"ok": True, "row": row})
            return

        if path == "/api/z-exclude":
            ziid = str(body.get("ziid") or "").strip().upper()
            slot = str(body.get("slot") or "").strip().upper()
            action = str(body.get("action") or "exclude").strip()
            entry = _store.by_ziid.get(ziid)
            if entry is None or not slot:
                self._json({"ok": False, "error": "unknown ziid/slot"}, 400)
                return
            ov_path = ROOT / "link_overrides.json"
            try:
                ov = json.loads(ov_path.read_text(encoding="utf-8-sig"))
            except Exception:
                ov = {}
            ze = ov.get("z_exclude") or {}
            cur = [s for s in (ze.get(ziid) or []) if s != slot]
            if action != "restore":
                cur.append(slot)
            cur = sorted(set(cur))
            if cur:
                ze[ziid] = cur
            elif ziid in ze:
                ze.pop(ziid)
            if ze:
                ov["z_exclude"] = ze
            else:
                ov.pop("z_exclude", None)
            tmp = ov_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(ov_path)
            _linker._load_overrides()
            ann = _store.annotations.get(ziid) or {}
            try:
                row = _linker.link(ziid, ann.get("ids") or "", entry=entry["entry"],
                                   code=entry["code"], source=(ann or {}).get("source") or "")
            except Exception as e:  # pragma: no cover
                self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
                return
            self._json({"ok": True, "link": row})
            return

        if path == "/api/source-link":
            ziid = str(body.get("ziid") or "").strip().upper()
            src = str(body.get("source") or "").strip().upper()
            action = str(body.get("action") or "link").strip()
            entry = _store.by_ziid.get(ziid)
            if entry is None or not src:
                self._json({"ok": False, "error": "unknown ziid/source"}, 400)
                return
            ov_path = ROOT / "link_overrides.json"
            try:
                ov = json.loads(ov_path.read_text(encoding="utf-8-sig"))
            except Exception:
                ov = {}
            goto = [g for g in (ov.get("goto") or []) if str(g.get("s") or "").upper() != src]
            if action == "link":
                goto.append({"s": src, "d": ziid})
            # exclude/restore：记进 source_exclude（人工否掉这个来源）
            se = ov.get("source_exclude") or {}
            cur = [x for x in (se.get(ziid) or []) if str(x).upper() != src]
            if action == "exclude":
                cur.append(src)
            if cur:
                se[ziid] = sorted(set(cur))
            elif ziid in se:
                se.pop(ziid)
            if se:
                ov["source_exclude"] = se
            else:
                ov.pop("source_exclude", None)
            if goto:
                ov["goto"] = goto
            else:
                ov.pop("goto", None)
            ex = [x for x in (ov.get("goto_exclude") or []) if str(x).upper() != src]
            if ex:
                ov["goto_exclude"] = ex
            else:
                ov.pop("goto_exclude", None)
            tmp = ov_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(ov_path)
            _linker._load_overrides()
            ann = _store.annotations.get(ziid) or {}
            try:
                row = _linker.link(ziid, ann.get("ids") or "", entry=entry["entry"],
                                   code=entry["code"], source=(ann or {}).get("source") or "")
            except Exception as e:  # pragma: no cover
                self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
                return
            self._json({"ok": True, "link": row})
            return

        if path == "/api/annotate":
            ziid = str(body.get("ziid") or "").strip().upper()
            ids = str(body.get("ids") or "").strip()
            entry = _store.by_ziid.get(ziid)
            if entry is None:
                self._json({"ok": False, "error": "unknown ziid"}, 400)
                return
            warning = ""
            if ids and parse_expr is not None:
                try:
                    parse_expr(ids)
                except Exception as e:
                    warning = f"IDS 语法检查未通过：{e}"
            pred = _pred.get(ziid) or {}
            ours, gs = pred.get("ours") or [], pred.get("gs") or []
            extra = {
                "source": _source_of(ids, ours, gs),
                "ours_top1": ours[0] if ours else "",
                "gs_top1": gs[0] if gs else "",
            }
            row = _store.save_annotation(ziid, ids, extra=extra)
            # 保存请求只写标注；lv 查询和 goto 生成丢给后台队列，避免 ids.zi.tools
            # 502 / 超时把保存卡十几秒。前端轮询 /api/link/<ziid> 拿结果。
            if row is None:
                _enqueue_unlink(ziid)
            else:
                _enqueue_link(ziid, ids, entry=entry["entry"], code=entry["code"],
                              source=(row or {}).get("source") or "")
            self._json({
                "ok": True,
                "row": row,
                "link": None,
                "linking": True,
                "link_error": "",
                "deleted": row is None,
                "warning": warning,
                "stats": _stats_payload(),
            })
            return

        self._notfound()

    # ---------------------------------------------------------------- export
    def _export(self, only: str = "single"):
        order = {r["ziid"]: r["entry"] for r in _store.entries}
        rows = list(_store.annotations.values())
        if only == "single":
            rows = [r for r in rows if r.get("source") != "ghzh"]
        elif only == "ghzh":
            rows = [r for r in rows if r.get("source") == "ghzh"]
        rows = sorted(rows, key=lambda r: order.get(r["ziid"], 10**9))
        cols = ("ziid", "entry", "page", "ids", "source", "ours_top1", "gs_top1", "saved_at")
        lines = ["\t".join(cols)]
        for r in rows:
            r = dict(r)
            pred = _pred.get(r["ziid"]) or {}
            ours, gs = pred.get("ours") or [], pred.get("gs") or []
            if not r.get("source"):
                r["source"] = _source_of(r.get("ids") or "", ours, gs)
            if not r.get("ours_top1"):
                r["ours_top1"] = ours[0] if ours else ""
            if not r.get("gs_top1"):
                r["gs_top1"] = gs[0] if gs else ""
            lines.append("\t".join(str(r.get(k, "")) for k in cols))
        body = ("\ufeff" + "\n".join(lines) + "\n").encode("utf-8")
        tag = {"single": "", "ghzh": "_ghzh", "all": "_all"}.get(only, "")
        name = "hanzihai_ids" + tag + "_annotations_" + dt.datetime.now().strftime("%Y%m%d") + ".tsv"
        self.send_response(200)
        self.send_header("Content-Type", "text/tab-separated-values; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    global _store, _glyphs, _pred, _linker, _sprites, _warmup_error

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--hh-dir", default="")
    ap.add_argument("--pdf", default="")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    _store = EntryStore(Path(args.hh_dir) if args.hh_dir else None)
    _glyphs = GlyphStore(Path(args.pdf) if args.pdf else None)
    _pred = Predictor()
    _linker = Linker()
    _sprites = SpriteStore()
    DATA.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_linker.load, daemon=True).start()
    threading.Thread(target=_build_ids_of, daemon=True).start()
    threading.Thread(target=_link_worker, daemon=True).start()

    if not _glyphs.available:
        _warmup_error = f"PDF 不可用：{_glyphs.pdf_path}"
    if not args.no_warmup:
        threading.Thread(target=_pred.warmup, daemon=True).start()

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    s = _store.stats()
    print(f"汉字海 IDS 工作台: {len(_store.entries):,} 条 · "
          f"单字标注 {s['annotated']:,} · GHZH 辅助 {s['ghzh']:,}")
    print(f"PDF: {_glyphs.pdf_path} ({'ok' if _glyphs.available else 'missing'})")
    print(f"http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
