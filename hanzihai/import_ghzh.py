r"""把 ghzh.tsv 直接灌进 Hanzihai 工作台，不再人工标注。

    ghzh.tsv：`条目号<TAB>IDS`，条目号 = 《汉字海》正文条目号（1–102434）。
    对每条 IDS 做和 yedict-data 同一口径的 normalize：
      1. 拆顶层逗号，按 compatibility 表把部首/兼容字折成统汉字；
      2. 调 ids.zi.tools/json 取 lv1；
      3. lv1 仍是 IDS → 用它；收敛成单字 → 改用该字在 U 组的第一条正规 ids；
      4. 结果写进 Hanzihai 的 annotations.ndjson（source=ghzh），已有标注不覆盖；
      5. 接着批量跑 linker，准备 goto。

    python hanzihai/import_ghzh.py --tsv "D:\Softwares\qq\document\ghzh.tsv"          # 预览
    python hanzihai/import_ghzh.py --tsv "..." --write                              # 落标注 + goto
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import EntryStore
from linker import Linker

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from idsparser.parser import parse_node, IDSLeaf, IDSComposite
except Exception:  # pragma: no cover
    parse_node = None

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SERVICE = "http://ids.zi.tools/json"
CACHE = DATA / "ghzh_lv_cache.json"
REPORT = DATA / "ghzh_normalize.ndjson"
YEDICT = Path(r"D:\AtomGit\yedict-data")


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


def canon(text: str, other: dict[str, str]) -> str:
    return "".join(other.get(ch, ch) for ch in text)


def load_compat() -> dict[str, str]:
    p = YEDICT / "_up" / "compat" / "compatibility.json"
    out: dict[str, str] = {}
    if not p.exists():
        return out
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return out
    for row in raw.get("rows") or []:
        try:
            src = chr(int(str(row[0]), 16))
            shown = str(row[1])
            if len(shown) == 1 and shown != src:
                out[src] = shown
        except Exception:
            continue
    return out


def load_lv1_reverse() -> dict[str, set[str]]:
    """char -> lv1 写法 的反表：把结构折回整字（本地、不依赖 ids.zi.tools）。"""
    rev: dict[str, set[str]] = collections.defaultdict(set)
    p = Path(r"D:\Github\ocr\ids\ids_lv1.txt")
    if not p.exists():
        return rev
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 2 or len(parts[0]) != 1:
            continue
        for cell in parts[1:]:
            for ids in cell.split(";"):
                ids = ids.strip()
                # 去末尾提交源标记，如 (.,T)
                while ids.endswith(")"):
                    k = ids.rfind("(")
                    if k < 0:
                        break
                    inner = ids[k + 1:-1]
                    if all(c.isalnum() or c in ",." for c in inner):
                        ids = ids[:k].strip()
                    else:
                        break
                if ids:
                    rev[ids].add(parts[0])
    return rev


def fold_local(ids: str, rev: dict[str, set[str]]) -> str:
    if parse_node is None:
        return ids
    try:
        node = parse_node(ids)
    except Exception:
        return ids

    def walk(n):
        if isinstance(n, IDSLeaf):
            return n.char + n.suffix
        if isinstance(n, IDSComposite):
            s = n.operator + (f"[{n.bracket_param}]" if n.bracket_param else "")
            s += "".join(walk(c) for c in n.children)
            chars = rev.get(s) or set()
            if len(chars) == 1:
                return next(iter(chars))
            return s
        return str(n)

    return walk(node)


def load_u_ids() -> dict[str, str]:
    """单字 → U 记录的第一条正规 ids（去提交源标记）。"""
    out: dict[str, str] = {}
    for path in sorted((YEDICT / "char").glob("U*.ndjson")):
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            i = (r.get("i") or "").strip()
            if not i:
                continue
            z = r.get("z") or ""
            if len(z) != 1:
                continue
            expr = split_top(i)[0]
            # 去末尾 (G,T)/(V) 之类的提交源
            while expr.endswith(")"):
                k = expr.rfind("(")
                if k < 0:
                    break
                inner = expr[k + 1:-1]
                if all(c.isalnum() or c in ",." for c in inner):
                    expr = expr[:k].strip()
                else:
                    break
            if expr:
                out.setdefault(z, expr)
    return out


def load_cache() -> dict:
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def fetch(batch: list[str], cache: dict) -> list[str]:
    todo = [s for s in dict.fromkeys(batch) if s and s not in cache]
    bad: list[str] = []
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        body = json.dumps({"ids": chunk}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(SERVICE, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            # 502/503/504 是整站不可用，二分只会把同一个错误放大几十倍。
            if e.code in (502, 503, 504) or len(chunk) == 1:
                for key in chunk:
                    cache[key] = {"error": True, "message": f"HTTP {e.code}"}
                    bad.append(key)
                continue
            mid = len(chunk) // 2
            bad += fetch(chunk[:mid], cache)
            bad += fetch(chunk[mid:], cache)
            continue
        except (urllib.error.URLError, TimeoutError) as e:
            for key in chunk:
                cache[key] = {"error": True, "message": f"{type(e).__name__}: {e}"}
                bad.append(key)
            continue
        for key in chunk:
            cache[key] = {
                "ids": (data.get("ids") or {}).get(key),
                "ids012": (data.get("ids012") or {}).get(key),
            }
        if i % 1000 == 0:
            print(f"  查询 {i + len(chunk)}/{len(todo)}", flush=True)
    return bad


def normalize_one(expr: str, cache: dict, u_ids: dict[str, str], other: dict[str, str],
                  rev: dict[str, set[str]] | None = None):
    base = canon(expr, other)
    hit = cache.get(base) or {}
    seq = hit.get("ids012") or []
    lv1 = seq[1] if len(seq) > 1 else (hit.get("ids") or "")
    lv2 = seq[2] if len(seq) > 2 else ""
    if not hit and rev is not None:
        folded = fold_local(base, rev)
        if folded != base:
            return folded, "local-fold", "", ""
        if base != expr:
            return base, "canon", "", ""
        return base, "unresolved", "", ""
    if lv1 and len(lv1) == 1 and lv1 != base:
        repl = u_ids.get(lv1) or lv1
        return repl, "char", lv1, lv2
    if lv1 and lv1 != base:
        return lv1, "rewrite", "", lv2
    if base != expr:
        return base, "canon", "", lv2
    return expr, "same", "", lv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=r"D:\Softwares\qq\document\ghzh.tsv")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--local", dest="offline", action="store_true",
                    help="不连 ids.zi.tools，用本地 ids_lv1 反表折叠")
    ap.add_argument("--refresh-ghzh", action="store_true",
                    help="用新结果覆盖已有 source=ghzh 的标注（不动人工标注）")
    ap.add_argument("--no-link", action="store_true")
    args = ap.parse_args()

    store = EntryStore()
    rows = []
    for line in open(args.tsv, encoding="utf-8"):
        if not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2 or not parts[0].strip().isdigit():
            continue
        rows.append((int(parts[0]), parts[1].strip()))
    if args.limit:
        rows = rows[: args.limit]
    print(f"TSV {len(rows):,} 条，去重…", flush=True)

    seen = set()
    tasks = []
    missing = []
    by_entry = {e["entry"]: e for e in store.entries}
    for entry, raw in rows:
        if entry in seen:
            continue
        seen.add(entry)
        item = by_entry.get(entry)
        if item is None:
            missing.append(entry)
            continue
        tasks.append((item, raw))
    print(f"可匹配 {len(tasks):,} 条，缺条目 {len(missing)} 条", flush=True)

    other = load_compat()
    u_ids = load_u_ids()
    rev = load_lv1_reverse()
    cache = load_cache()
    exprs = []
    for _, raw in tasks:
        for e in split_top(raw):
            exprs.append(canon(e, other))
    print(f"待查写法 {len(set(exprs)):,}（缓存 {len(cache):,}）", flush=True)
    bad = fetch(exprs, cache) if not args.offline else []
    if not args.offline:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    report = []
    for item, raw in tasks:
        outs, actions, chars, lv1s, lv2s = [], [], [], [], []
        for e in split_top(raw):
            norm, action, ch, lv2 = normalize_one(e, cache, u_ids, other, rev)
            if norm not in outs:
                outs.append(norm)
            actions.append(action)
            if ch:
                chars.append(ch)
            if lv2:
                lv2s.append(lv2)
        normalized = ",".join(outs)
        report.append({
            "entry": item["entry"],
            "ziid": item["ziid"],
            "raw": raw,
            "normalized": normalized,
            "action": "+".join(sorted(set(actions))),
            "char": ",".join(dict.fromkeys(chars)),
            "lv2": ",".join(dict.fromkeys(lv2s)),
        })
    counts = collections.Counter(r["action"] for r in report)
    print("normalize:", dict(counts), "bad", len(bad), flush=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report),
                     encoding="utf-8")
    print("报告 ->", REPORT, flush=True)

    if not args.write:
        print("预览，不写；加 --write 落标注 + 跑 goto")
        for r in report[:8]:
            print(r["ziid"], r["raw"], "=>", r["normalized"], r["action"])
        return

    # 已有标注不覆盖；只补没有的条目。
    ann_path = DATA / "annotations.ndjson"
    existing = {}
    if ann_path.exists():
        for line in ann_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["ziid"]] = r
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    added = []
    refreshed = []
    conflicts = 0
    for r in report:
        z = r["ziid"]
        row = {
            "ziid": z,
            "entry": r["entry"],
            "page": store.by_ziid[z]["page"],
            "ids": r["normalized"],
            "saved_at": now,
            "source": "ghzh",
        }
        if z in existing:
            if args.refresh_ghzh and existing[z].get("source") == "ghzh":
                existing[z] = row
                refreshed.append(row)
            else:
                conflicts += 1
            continue
        existing[z] = row
        added.append(row)
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    order = {e["ziid"]: e["entry"] for e in store.entries}
    body = "".join(json.dumps(existing[z], ensure_ascii=False) + "\n"
                   for z in sorted(existing, key=lambda x: order.get(x, 10**9)))
    tmp = ann_path.with_suffix(".tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(ann_path)
    print(f"标注写入 +{len(added):,}，刷新 {len(refreshed):,}，已有 {conflicts} 条保留", flush=True)

    if args.no_link:
        return
    linker = Linker()
    print("建 U/W 索引…", flush=True)
    linker.load()
    # 让 linker 不再逐条请求服务：normalize 已经拿到了 lv1/lv2。
    for r in report:
        row = existing.get(r["ziid"]) or {}
        if row.get("source") == "ghzh":
            lv2 = r.get("lv2") or ""
            linker.lv_cache[r["normalized"]] = {
                "lv1": r["normalized"], "lv2": lv2 or None, "folded": lv2 or None,
            }
    print("批量 link…", flush=True)
    work = added + refreshed
    done = 0
    for row in work:
        item = store.by_ziid[row["ziid"]]
        try:
            linker.link(row["ziid"], row["ids"], entry=item["entry"], code=item["code"],
                        offline=True, persist=False, generate=False, source="ghzh")
            done += 1
        except Exception as e:
            print(f"  ! {row['ziid']}: {e}", flush=True)
        if done and done % 2000 == 0:
            print(f"  link {done}/{len(work)}", flush=True)
    linker._save_links()
    c = linker.generate()
    print(f"完成：link {done}/{len(work)}；goto hz={c['hz']} z={c['z']} extra={c['extra']}",
          flush=True)


if __name__ == "__main__":
    main()
