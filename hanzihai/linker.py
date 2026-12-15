"""把《汉字海》标注接回 yedict-data：lv1/lv2 → 匹配 ids → 准备 goto。

一条标注的流程：

    ids ──ids.zi.tools──> lv1 / lv2
                          │
                          ├─ 在 char/U*.ndjson、char/W*.ndjson 的 `i` 里找唯一写法
                          ├─ lv2 是单字时，再按 U/W 记录的 `z` 码位找
                          └─ 得到 Hanzihai → U/W 的 goto

旧《中华字海》页位（Z0–ZH）由 books/zihai 的 `t` 指到 U/W；如果这个目标正好是
Hanzihai 条目匹配到的目标，就准备：

    Z00101 -> ZI0000        （books/zihai 的页位 → 新字海条目）
    ZI0000 -> U04E00        （字海条目 → 已有 U/W 记录）

只写 `hanzihai/data/goto/` 预览，不改 yedict-data。
"""
from __future__ import annotations

import collections
import datetime as dt
import glob
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# idsparser 在仓库根目录（hanzihai 的上一级），保证从任意 cwd 启动都能导入。
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

try:
    from idsparser.parser import parse_node, IDSLeaf, IDSComposite
    from idsparser.normalize_expression import normalise_expression
except Exception:  # pragma: no cover
    parse_node = None
    normalise_expression = None

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
GOTO = DATA / "goto"
LV_CACHE = DATA / "lv_cache.json"
LINKS = DATA / "links.ndjson"
OVERRIDES = ROOT / "link_overrides.json"
SERVICE = "http://ids.zi.tools/json"

REPO_DATA = Path(os.environ.get("YEDICT_DATA_DIR") or r"D:\AtomGit\yedict-data")

IDC = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿㇯"
BRACKET = re.compile(r"\[[^\]]*\]")
SOURCE_TAG = re.compile(r"\(([A-Za-z0-9,.\s]+)\)$")


def split_top(text: str) -> list[str]:
    out, buf, depth = [], [], 0
    for ch in text:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return [x.strip() for x in out if x.strip()]


def strip_source(text: str) -> str:
    text = (text or "").strip()
    while True:
        m = SOURCE_TAG.search(text)
        if not m:
            break
        text = text[: m.start()].strip()
    return text


def clean_exprs(text: str, other: dict[str, str] | None = None) -> list[str]:
    """一条 ids 字段 → 去源标记/去位置参数后的候选写法。"""
    out: list[str] = []
    for e in split_top(text or ""):
        e = strip_source(e).lstrip("〾")
        e = BRACKET.sub("", e)
        # 模型/标注里偶尔带 {?n 参考字} 前缀；比对时丢掉。
        e = re.sub(r"^\{[^}]*\}", "", e).strip()
        if other:
            e = "".join(other.get(c, c) for c in e)
        if e and e not in out:
            out.append(e)
    return out


_REV_CACHE: dict[str, set[str]] | None = None


def _lv1_reverse() -> dict[str, set[str]]:
    """ids_lv1.txt 反表：结构串 → 整字，用于 ids.zi.tools 不可用时本地折叠。"""
    global _REV_CACHE
    if _REV_CACHE is not None:
        return _REV_CACHE
    rev: dict[str, set[str]] = collections.defaultdict(set)
    p = Path(r"D:\Github\ocr\ids\ids_lv1.txt")
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 2 or len(parts[0]) != 1:
                continue
            for cell in parts[1:]:
                for ids in cell.split(";"):
                    ids = ids.strip()
                    while ids.endswith(")"):
                        k = ids.rfind("(")
                        if k < 0 or not all(c.isalnum() or c in ",." for c in ids[k + 1:-1]):
                            break
                        ids = ids[:k].strip()
                    if ids:
                        rev[ids].add(parts[0])
    _REV_CACHE = rev
    return rev


def _local_lv(ids: str) -> dict:
    """不联网的保守 lv1：只做结构折叠；折不动就原样。"""
    if not ids:
        return {"lv1": None, "lv2": None, "local": True}
    rev = _lv1_reverse()
    if normalise_expression is not None:
        try:
            return {"lv1": normalise_expression(ids) or ids, "lv2": None, "local": True}
        except Exception:
            pass
    if parse_node is None:
        return {"lv1": ids, "lv2": None, "local": True}

    def walk(n):
        if isinstance(n, IDSLeaf):
            return n.char + n.suffix
        if isinstance(n, IDSComposite):
            s = n.operator + (f"[{n.bracket_param}]" if n.bracket_param else "")
            s += "".join(walk(c) for c in n.children)
            chars = rev.get(s) or set()
            return next(iter(chars)) if len(chars) == 1 else s
        return str(n)

    try:
        folded = walk(parse_node(ids))
    except Exception:
        folded = ids
    return {"lv1": folded, "lv2": None, "local": True}


ZHAI_LAST_PAGE = 1781


def slot_page(slot: str) -> int:
    """页位号 → 印刷页：Z + 页桶(0-9,A-H) + (页%100)*100 + 页内位次。"""
    try:
        bucket = int(slot[1], 36)
        return bucket * 100 + int(slot[2:6]) // 100
    except Exception:
        return 99999


def in_book_slot(slot: str) -> bool:
    return len(slot) == 6 and slot[:1] == "Z" and slot[1:2] not in ("I", "J") \
        and slot_page(slot) <= ZHAI_LAST_PAGE


class Linker:
    def __init__(self, data_dir: Path | None = None, repo_data: Path | None = None):
        self.data_dir = data_dir or DATA
        self.repo = repo_data or REPO_DATA
        self.lock = threading.Lock()
        self.u_index: dict[str, set[str]] = collections.defaultdict(set)
        self.w_index: dict[str, set[str]] = collections.defaultdict(set)
        self.u_char: dict[str, set[str]] = collections.defaultdict(set)
        self.w_char: dict[str, set[str]] = collections.defaultdict(set)
        self.records: dict[str, dict] = {}
        self.z_index: dict[str, set[str]] = collections.defaultdict(set)
        self.slots_by_target: dict[str, list[str]] = collections.defaultdict(list)
        self.links: dict[str, dict] = {}
        self.lv_cache: dict[str, dict] = {}
        self.other: dict[str, str] = {}
        self.overrides: dict = {}
        self.slot_owner: dict[str, str] = {}
        self.redirect: dict[str, str] = {}
        self.annotation_sources: dict[str, str] = {}
        self._service_down_until = 0.0
        self._loaded = False
        self._load_compat()
        self._load_overrides()
        self._load_annotation_sources()
        self._load_links()
        self._load_lv_cache()
        try:
            self.generate()
        except OSError:
            pass

    def _load_overrides(self) -> None:
        if not OVERRIDES.exists():
            return
        try:
            self.overrides = json.loads(OVERRIDES.read_text(encoding="utf-8"))
        except Exception:
            self.overrides = {}
        # goto 里的 Z 页位 → ZI/ZJ 是人工指派的页位归属，优先于 ids 匹配。
        self.slot_owner: dict[str, str] = {}
        for row in self.overrides.get("goto") or []:
            s = str(row.get("s") or "").upper()
            d = str(row.get("d") or "").upper()
            if len(s) == 6 and s.startswith("Z") and s[1:2] not in ("I", "J") and d[:2] in ("ZI", "ZJ"):
                self.slot_owner[s] = d

    # ---------------------------------------------------------------- load
    def _load_compat(self) -> None:
        p = self.repo / "_up" / "compat" / "compatibility.json"
        if not p.exists():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return
        for row in raw.get("rows") or []:
            try:
                cp, shown = str(row[0]), str(row[1])
                if len(shown) == 1 and int(cp, 16):
                    ch = chr(int(cp, 16))
                    if ch != shown:
                        self.other[ch] = shown
            except Exception:
                continue

    def _load_annotation_sources(self) -> None:
        """标注来源：ghzh 是总表补录，优先级低于逐条标注。"""
        p = DATA / "annotations.ndjson"
        if not p.exists():
            return
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            z = str(row.get("ziid") or "").upper()
            if z:
                self.annotation_sources[z] = str(row.get("source") or "")

    def _load_links(self) -> None:
        if not LINKS.exists():
            return
        for line in LINKS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ziid"):
                self.links[row["ziid"]] = row

    def _load_lv_cache(self) -> None:
        if LV_CACHE.exists():
            try:
                self.lv_cache = json.loads(LV_CACHE.read_text(encoding="utf-8"))
            except Exception:
                self.lv_cache = {}
        try:
            self._lv_mtime = LV_CACHE.stat().st_mtime
        except OSError:
            self._lv_mtime = 0.0

    def refresh_lv(self, every: float = 45.0) -> None:
        """预热脚本会往 lv_cache.json 里灌结果，这里定期跟进（内存里的值优先）。"""
        now = time.time()
        if now - getattr(self, "_lv_check", 0.0) < every:
            return
        self._lv_check = now
        try:
            mtime = LV_CACHE.stat().st_mtime
        except OSError:
            return
        if mtime == getattr(self, "_lv_mtime", 0.0):
            return
        self._lv_mtime = mtime
        try:
            disk = json.loads(LV_CACHE.read_text(encoding="utf-8"))
        except Exception:
            return
        for k, v in disk.items():
            if k not in self.lv_cache:
                self.lv_cache[k] = v

    def _save_lv_cache(self) -> None:
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = LV_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.lv_cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(LV_CACHE)

    def load(self) -> None:
        """建 U/W 写法索引、旧字海页位索引。只跑一次。"""
        if self._loaded:
            return
        with self.lock:
            if self._loaded:
                return
            self._load_char_index()
            self._load_z_index()
            self._load_slots()
            self._load_redirects()
            self._loaded = True

    def _load_redirects(self) -> None:
        """redirect/*.ndjson 里「页位 → 汉字海条目」的现成指向，用来避免两条目抢同一页位。"""
        self.redirect = {}
        for path in sorted(glob.glob(str(self.repo / "redirect" / "*.ndjson"))):
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                s = str(r.get("s") or "").upper()
                d = str(r.get("d") or "").upper()
                if s and d:
                    self.redirect[s] = d
        self._load_redirect_rev()

    def _load_redirect_rev(self) -> None:
        self.redirect_rev = collections.defaultdict(list)
        for s, d in self.redirect.items():
            self.redirect_rev[d].append(s)

    def _load_char_index(self) -> None:
        for group, idx, cidx in (("U", self.u_index, self.u_char), ("W", self.w_index, self.w_char)):
            for path in sorted(glob.glob(str(self.repo / "char" / f"{group}*.ndjson"))):
                for line in open(path, encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    z = str(r.get("id") or "").upper()
                    if not z:
                        continue
                    self.records[z] = {
                        "id": z,
                        "group": z[0],
                        "i": r.get("i") or "",
                        "z": r.get("z") or "",
                        "goto": (r.get("goto") or "").upper(),
                    }
                    for e in clean_exprs(r.get("i") or "", self.other):
                        idx[e].add(z)
                    ch = r.get("z") or ""
                    if len(ch) == 1:
                        cidx[ch].add(z)

    def _load_z_index(self) -> None:
        for path in sorted(glob.glob(str(self.repo / "char" / "Z*.ndjson"))):
            name = os.path.basename(path)
            prefix = name[:2].upper()
            if prefix in ("ZI", "ZJ"):
                continue
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                z = str(r.get("id") or "").upper()
                for e in clean_exprs(r.get("i") or "", self.other):
                    self.z_index[e].add(z)
                ch = r.get("z") or ""
                if len(ch) == 1:
                    self.z_index[ch].add(z)

    def _load_slots(self) -> None:
        for path in sorted(glob.glob(str(self.repo / "books" / "zihai" / "Z*.ndjson"))):
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                s = str(r.get("s") or "").upper()
                t = str(r.get("t") or "").upper()
                if s and t and s[1:2] not in ("I", "J"):
                    self.slots_by_target[t].append(s)

    # ---------------------------------------------------------------- lv1/lv2
    def fetch_lv(self, ids: str, offline: bool = False) -> dict:
        hit = self.lv_cache.get(ids)
        if hit and not hit.get("error"):
            return hit
        if offline:
            return _local_lv(ids)
        # 服务 502 后 10 分钟内直接走本地折叠，别让每次保存都等 20 秒超时。
        if time.time() < self._service_down_until:
            return _local_lv(ids)
        body = json.dumps({"ids": [ids]}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            SERVICE, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=4) as r:
                data = json.loads(r.read().decode("utf-8"))
            seq = (data.get("ids012") or {}).get(ids) or []
            row = {
                "lv1": seq[1] if len(seq) > 1 else None,
                "lv2": seq[2] if len(seq) > 2 else None,
                "folded": (data.get("ids") or {}).get(ids),
                "error": False,
                "local": False,
                "fetched_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            self._service_down_until = 0.0
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            # 502/超时都不算这条标注的错：本地折叠照样能接 goto；过几分钟再试服务。
            self._service_down_until = time.time() + 600
            row = _local_lv(ids)
            row.update({"error": False, "local": True, "message": f"{type(e).__name__}: {e}"})
        with self.lock:
            self.lv_cache[ids] = row
            self._save_lv_cache()
        return row

    # ---------------------------------------------------------------- match
    def _resolve(self, ziid: str) -> str:
        """沿 goto 走到最终 U/W 记录，避免把 goto 挂在中间阶段。"""
        seen = set()
        cur = ziid
        while cur and cur not in seen:
            seen.add(cur)
            rec = self.records.get(cur)
            nxt = (rec or {}).get("goto") or ""
            if not nxt or nxt == cur:
                return cur
            cur = nxt
        return cur

    def find_code_target(self, code: str) -> dict | None:
        code = (code or "").strip().upper()
        if not code:
            return None
        uid = "U" + code.zfill(5)
        if uid in self.records:
            return {"kind": "U", "ziid": uid, **self._target_info(uid, "code")}
        return None

    def find_targets(self, ids: str, lv1: str | None, lv2: str | None, code: str = "") -> tuple[list[dict], list[dict]]:
        # 单字 lv1/lv2 先按「记录的 z 就是这个字」找：这样「一」命中 U04E00，
        # 不会被部首 ⼀（U02F00）或笔画 ㇐（U031D0）的 `i` 写法抢走。
        for key in (lv2, lv1):
            if key and len(key) == 1:
                u_exact = self.u_char.get(key) or set()
                if len(u_exact) == 1:
                    z = next(iter(u_exact))
                    return ([{"kind": "U", "ziid": z, **self._target_info(z, "lv2")}], [])
                if len(u_exact) > 1:
                    return ([], [{"kind": "U", "ziid": z, **self._target_info(z, "ambiguous")}
                                 for z in sorted(u_exact)])
                w_exact = self.w_char.get(key) or set()
                if len(w_exact) == 1:
                    z = self._resolve(next(iter(w_exact)))
                    return ([{"kind": z[0], "ziid": z, **self._target_info(z, "lv2")}], [])
                if len(w_exact) > 1:
                    return ([], [{"kind": "W", "ziid": z, **self._target_info(z, "ambiguous")}
                                 for z in sorted(w_exact)])

        keys = [x for x in (ids, lv1, lv2) if x]
        u_hits: dict[str, str] = {}
        w_hits: dict[str, str] = {}
        for key in keys:
            for e in clean_exprs(key, self.other):
                for z in self.u_index.get(e, ()):
                    u_hits.setdefault(z, key)
                for z in self.w_index.get(e, ()):
                    w_hits.setdefault(z, key)
        for key in (lv2, lv1):
            if key and len(key) == 1:
                for z in self.u_char.get(key, ()):
                    u_hits.setdefault(z, key)
                for z in self.w_char.get(key, ()):
                    w_hits.setdefault(z, key)

        by = "ids"
        targets: list[dict] = []
        ambiguous: list[dict] = []
        if len(u_hits) == 1:
            z = next(iter(u_hits))
            targets.append({"kind": "U", "ziid": z, **self._target_info(z, by)})
        elif len(u_hits) > 1:
            ambiguous += [{"kind": "U", "ziid": z, **self._target_info(z, "ambiguous")} for z in sorted(u_hits)]
        elif len(w_hits) == 1:
            z = self._resolve(next(iter(w_hits)))
            kind = z[0] if z else "W"
            targets.append({"kind": kind, "ziid": z, **self._target_info(z, by)})
        elif len(w_hits) > 1:
            ambiguous += [{"kind": "W", "ziid": z, **self._target_info(z, "ambiguous")} for z in sorted(w_hits)]
        return targets, ambiguous[:12]

    def _target_info(self, ziid: str, by: str) -> dict:
        rec = self.records.get(ziid) or {}
        return {"ids": rec.get("i") or "", "z": rec.get("z") or "", "by": by}

    def find_z_sources(self, target: dict | None, ids: str, lv1: str | None,
                       lv2: str | None, code: str = "", ziid: str = "") -> list[str]:
        sources: set[str] = set()
        if target:
            sources.update(self.slots_by_target.get(target["ziid"], ()))
        if code:
            try:
                ch = chr(int(code, 16))
                sources.update(self.z_index.get(ch, ()))
            except ValueError:
                pass
        for key in (ids, lv1, lv2):
            if not key:
                continue
            for e in clean_exprs(key, self.other):
                sources.update(self.z_index.get(e, ()))
            if len(key) == 1:
                sources.update(self.z_index.get(key, ()))
        # 页位号只保留 Z0–ZH 且在书内（≤1781 页）；ZI/ZJ 是本期新条目，
        # 页 1782 起是汉字海的编号（不是字海书上的格），不参与页位匹配。
        out = sorted(s for s in sources if in_book_slot(s))
        # 页位已经被别的条目占着（redirect 里指向另一个 ZI）就不再提议，先到先得；
        # 想抢回来写在 link_overrides.json 的 entries/goto 里。
        if ziid:
            z0 = ziid.upper()
            if self.redirect:
                out = [s for s in out if not (self.redirect.get(s) and self.redirect[s] != z0)]
            # 人工指派的页位归属（goto 里的 Z 页位 → ZI）压倒 ids 匹配。
            owned = {s for s, o in self.slot_owner.items() if o == z0}
            if owned:
                sources.update(owned)
                out = sorted(set(out) | owned)
            if self.slot_owner:
                out = [s for s in out if not (self.slot_owner.get(s) and self.slot_owner[s] != z0)]
        return out

    # ---------------------------------------------------------------- public
    def link(self, ziid: str, ids: str, entry: int = 0, code: str = "",
             offline: bool = False, persist: bool = True, generate: bool = True,
             source: str = "") -> dict:
        self.load()
        ids = (ids or "").strip()
        lv = self.fetch_lv(ids, offline=offline) if ids else {}
        lv1, lv2 = lv.get("lv1"), lv.get("lv2")
        targets, ambiguous = self.find_targets(ids, lv1, lv2)
        lv_target = targets[0] if len(targets) == 1 else None
        code_target = self.find_code_target(code)
        forced = (self.overrides.get("entries") or {}).get(ziid)
        forced_target = None
        if forced:
            forced_target = {"kind": forced[0], "ziid": forced, **self._target_info(forced, "override")}
        # 码位是「这个条目已经是哪个 U 字」的精确答案；ids 匹配是「它像哪个字」。
        # 两者都有且不同时：Hanzihai 条目 goto 码位（精确），旧 Z 页位按 ids
        # 匹配挂到 Hanzihai（保持 Z → ZI/ZJ → U/W 的两级链）。
        # link_overrides.json 的 entries 是人工裁决，优先级最高。
        target = forced_target or code_target or lv_target
        z_target = forced_target or lv_target or code_target
        # link_overrides.json 的 goto_exclude：人工判定「这条不 goto 任何字」（比如正字不对）
        if ziid in {str(z).upper() for z in (self.overrides.get("goto_exclude") or [])}:
            target = None
            z_target = None   # 不认这个字，也就不该再去认它的页位
        zs = self.find_z_sources(z_target, ids, lv1, lv2, code=code, ziid=ziid)
        # link_overrides.json 的 z_exclude：人工否掉的页位，不再提议挂过来
        excluded = {str(s).upper() for s in ((self.overrides.get("z_exclude") or {}).get(ziid) or [])}
        if excluded:
            zs = [s for s in zs if s not in excluded]
        # 其它组记录（P/T/N/Z…，非字海页位）：已经汇入本条目的 / 还挂在同一个本字上的
        others: list[dict] = []
        other_excluded = {str(x).upper() for x in ((self.overrides.get("source_exclude") or {}).get(ziid) or [])}
        if target:
            tz = target["ziid"]
            ov = {}
            for g in (self.overrides.get("goto") or []):
                ov[str(g.get("s") or "").upper()] = str(g.get("d") or "").upper()

            def _is_slot(x: str) -> bool:
                # 任何 Z 页位（含书外页 1782+）都算页位，不进「其它组」
                return len(x) == 6 and x[:1] == "Z" and x[1:2] not in ("I", "J")

            seen: set[str] = set()
            for s in sorted(self.redirect_rev.get(ziid, [])):
                if _is_slot(s) or s == ziid:
                    continue
                others.append({"s": s, "d": ziid, "group": s[:1], "linked": True})
                seen.add(s)
            for s in sorted(ov):
                if ov[s] == ziid and s != ziid and not _is_slot(s) and s not in seen:
                    others.append({"s": s, "d": ziid, "group": s[:1], "linked": True})
                    seen.add(s)
            for s in sorted(self.redirect_rev.get(tz, [])):
                if _is_slot(s) or s == ziid or s in seen:
                    continue
                linked = ov.get(s) == ziid
                others.append({"s": s, "d": ziid if linked else tz, "group": s[:1], "linked": linked})
                seen.add(s)
            # 再往下一层：中间记录（如已并入的 W 号）自己的旧号（PI → WJ…）
            for w in sorted(self.redirect_rev.get(tz, [])):
                if _is_slot(w):
                    continue
                for s in sorted(self.redirect_rev.get(w, [])):
                    if _is_slot(s) or s == ziid or s in seen:
                        continue
                    others.append({"s": s, "d": w, "group": s[:1], "linked": False})
                    seen.add(s)
            if other_excluded:
                others = [o for o in others if o["s"] not in other_excluded]
        row = {
            "ziid": ziid,
            "entry": int(entry) if entry else None,
            "source": source or self.annotation_sources.get(ziid, ""),
            "ids": ids,
            "lv1": lv1,
            "lv2": lv2,
            "folded": lv.get("folded"),
            "target": target,
            "lv_target": lv_target,
            "z_target": z_target,
            "forced": bool(forced),
            "ambiguous": ambiguous,
            "hz_goto": ({"s": ziid, "d": target["ziid"]} if target else None),
            "z_count": len(zs),
            "z_excluded": sorted(excluded),
            "other_sources": others,
            "other_excluded": sorted(other_excluded),
            "z_sources": zs,
            "z_preview": zs[:200],
            "z_goto": ([{"s": s, "d": ziid} for s in zs[:20]] if zs else []),
            "lv_error": "" if not lv.get("error") else "ids.zi.tools 不可用（已用本地折叠）",
            "linked_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        with self.lock:
            self.links[ziid] = row
            if persist:
                self._append_link(row)
                if generate:
                    self.generate()
        return row

    def unlink(self, ziid: str) -> dict:
        with self.lock:
            self.links.pop(ziid, None)
            self._save_links()
            return self.generate()

    def _append_link(self, row: dict) -> None:
        """只追加一条，别每条保存都重写 2 万多行 links.ndjson。"""
        DATA.mkdir(parents=True, exist_ok=True)
        with LINKS.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

    def _save_links(self) -> None:
        DATA.mkdir(parents=True, exist_ok=True)
        rows = sorted(self.links.values(), key=lambda r: r.get("ziid") or "")
        tmp = LINKS.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                       encoding="utf-8")
        tmp.replace(LINKS)

    def generate(self) -> dict:
        """从所有已标注条目重算 goto 预览文件。"""
        GOTO.mkdir(parents=True, exist_ok=True)
        extra = []
        extra_sources = set()
        for r in self.overrides.get("goto") or []:
            s = str(r.get("s") or "").upper()
            d = str(r.get("d") or "").upper()
            if s and d and s != d:
                extra.append({"s": s, "d": d})
                extra_sources.add(s)
        hz: dict[str, dict] = {}
        zmap: dict[str, tuple[str, str]] = {}
        report = []

        def priority(r: dict):
            # ghzh 是整表补录，先处理；逐条标注后处理并覆盖同一个 Z 页位。
            src = self.annotation_sources.get(r.get("ziid") or "") or r.get("source") or ""
            return (1 if src == "ghzh" else 0, r.get("linked_at") or "", r.get("ziid") or "")

        for row in sorted(self.links.values(), key=priority):
            target = row.get("target") or {}
            if target and target.get("ziid") and row["ziid"] not in extra_sources:
                hz[row["ziid"]] = {"s": row["ziid"], "d": target["ziid"]}
            if target:
                # 后标的覆盖先标的；同一个旧页位只留一个方向。
                for s in row.get("z_sources") or []:
                    if s not in extra_sources:
                        zmap[s] = (row["ziid"], row.get("linked_at") or "")
            report.append({
                "ziid": row["ziid"],
                "entry": row.get("entry") or "",
                "ids": row.get("ids") or "",
                "lv1": row.get("lv1") or "",
                "lv2": row.get("lv2") or "",
                "target": (target or {}).get("ziid") or "",
                "kind": (target or {}).get("kind") or "",
                "by": (target or {}).get("by") or "",
                "source": self.annotation_sources.get(row["ziid"]) or row.get("source") or "",
                "z_count": row.get("z_count") or 0,
                "note": row.get("lv_error") or "",
            })

        hz_rows = [hz[k] for k in sorted(hz)]
        z_rows = [{"s": s, "d": zmap[s][0]} for s in sorted(zmap)]
        (GOTO / "goto_hz.ndjson").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in hz_rows), encoding="utf-8")
        (GOTO / "goto_z.ndjson").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in z_rows), encoding="utf-8")
        (GOTO / "goto_extra.ndjson").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in extra), encoding="utf-8")
        cols = ["ziid", "entry", "ids", "lv1", "lv2", "target", "kind", "by", "source", "z_count", "note"]
        (GOTO / "report.tsv").write_text(
            "\t".join(cols) + "\n" +
            "".join("\t".join(str(r.get(c, "")) for c in cols) + "\n" for r in report),
            encoding="utf-8")
        return {"hz": len(hz_rows), "z": len(z_rows), "extra": len(extra), "entries": len(report)}

    def counts(self) -> dict:
        extra_sources = {str(r.get("s") or "").upper() for r in (self.overrides.get("goto") or [])}
        zs: set[str] = set()
        for r in self.links.values():
            if not (r.get("target") or {}).get("ziid"):
                continue
            for s in r.get("z_sources") or []:
                if s not in extra_sources:
                    zs.add(s)
        return {
            "hz": sum(1 for r in self.links.values()
                      if (r.get("target") or {}).get("ziid") and r["ziid"] not in extra_sources),
            "z": len(zs),
            "extra": len(self.overrides.get("goto") or []),
            "entries": len(self.links),
        }
