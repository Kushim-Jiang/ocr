r"""把《汉字海》前 N 条（默认 300）的 char + goto 写进 yedict-data。

    python hanzihai/push_first300.py            # 预览
    python hanzihai/push_first300.py --write

写：
    char/ZI.ndjson          前 N 条（全部是 I 组）
    redirect/ZI.ndjson      ZIxxx → U/W
    redirect/Z0..ZH.ndjson  Z页位 → ZIxxx

只追加，不覆盖已有 redirect；已存在且目标不同的只报告。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import EntryStore

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
YEDICT = Path(r"D:\AtomGit\yedict-data")
LIMIT = 300
BASE_O = 230000


def read_ndjson(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=LIMIT)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--data", default=str(YEDICT))
    args = ap.parse_args()
    repo = Path(args.data)

    store = EntryStore()
    ann = store.annotations
    links = {r["ziid"]: r for r in read_ndjson(DATA / "links.ndjson")}
    entries = [e for e in store.entries if e["entry"] <= args.limit]
    try:
        _ov = json.loads((ROOT / "link_overrides.json").read_text(encoding="utf-8-sig"))
    except Exception:
        _ov = {}
    # 正字（sf）现在不是 char 字段，而是 gloss 里的独立行 {"id":..,"sf_h":".."}
    sf_map = {k.upper(): v for k, v in ((_ov.get("sf_h") or _ov.get("sf")) or {}).items()}

    char_rows = []
    sf_rows: list[dict] = []
    for e in entries:
        a = ann.get(e["ziid"]) or {}
        ids = (a.get("ids") or "").strip()
        z = ""
        code = (e.get("code") or "").strip()
        if code:
            try:
                z = chr(int(code, 16))
            except ValueError:
                z = ""
        row = {"id": e["ziid"]}
        if z:
            row["z"] = z
        if e.get("radical"):
            row["r"] = e["radical"]
        if e.get("strokes"):
            row["st"] = int(e["strokes"])
        if ids:
            row["i"] = ids
        if sf_map.get(e["ziid"]):
            sf_rows.append({"id": e["ziid"], "sf_h": sf_map[e["ziid"]]})
        row["o"] = BASE_O + int(e["entry"])
        # ZI/ZJ 本身就是《汉字海》的条目号，不再写 sn
        char_rows.append(row)

    # goto：只取前 N 条的源；Z 页位也限定目标在前 N 条
    hz = []
    zmap: dict[str, str] = {}
    for e in entries:
        r = links.get(e["ziid"]) or {}
        target = (r.get("target") or {}).get("ziid")
        if target:
            hz.append({"s": e["ziid"], "d": target})
        for s in r.get("z_sources") or []:
            zmap[s] = e["ziid"]
    # 人工指定且在范围内
    for row in read_ndjson(DATA / "goto" / "goto_extra.ndjson"):
        s, d = row.get("s", ""), row.get("d", "")
        if s and d and (s.startswith("ZI") or s.startswith("ZJ")):
            try:
                n = int(s[2:], 16) + 1
            except ValueError:
                continue
            if n <= args.limit:
                hz.append({"s": s, "d": d})
        elif d.startswith(("ZI", "ZJ")):
            # 任何组（P/T/N/Z 页位…）指向汉字海条目的汇入都写进 redirect
            if d in {e["ziid"] for e in entries}:
                zmap[s] = d

    hz = list({(r["s"], r["d"]): r for r in hz}.values())
    print(f"char {len(char_rows)} 条，goto_hz {len(hz)} 条，goto_z {len(zmap)} 条")
    print("char 示例:", json.dumps(char_rows[:3], ensure_ascii=False))
    print("goto 示例:", hz[:3], list(zmap.items())[:3])

    if not args.write:
        print("预览，不写；加 --write")
        return

    char_path = repo / "char" / "ZI.ndjson"
    gloss_path = repo / "gloss" / "ZI.ndjson"
    old_char = read_ndjson(char_path)
    merged = {r.get("id"): r for r in old_char}
    added = 0
    updated = 0
    for r in char_rows:
        if r["id"] in merged:
            if merged[r["id"]] != r:
                updated += 1
        else:
            added += 1
        merged[r["id"]] = r
    body = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for r in sorted(merged.values(), key=lambda x: x["id"]))
    tmp = char_path.with_suffix(".tmp")
    tmp.write_text(body, encoding="utf-8", newline="\n")
    tmp.replace(char_path)
    print(f"char/ZI.ndjson +{added} 新增 / {updated} 更新（共 {len(merged)}）")

    # 正字：gloss 里的独立行 {"id":..,"sf_h":".."}；同一条只留一行
    if sf_rows:
        old_gloss = read_ndjson(gloss_path)
        want = {r["id"]: r["sf_h"] for r in sf_rows if r.get("id") and r.get("sf_h")}
        kept = [r for r in old_gloss if not (r.get("id") in want and "sf_h" in r)]
        have_ids = {r.get("id") for r in kept if "sf_h" in r}
        new_rows = [{"id": i, "sf_h": v} for i, v in want.items() if i not in have_ids]
        rows = kept + new_rows
        rows.sort(key=lambda r: (r.get("id") or "", r.get("o") or 0))
        body = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
        tmp = gloss_path.with_suffix(".tmp")
        tmp.write_text(body, encoding="utf-8", newline="\n")
        tmp.replace(gloss_path)
        print(f"gloss/ZI.ndjson 正字 sf_h +{len(new_rows)}（共 {len(rows)} 行）")

    # 按源前缀合并 redirect：写回时保持「按 s 升序」。
    # 以前是直接往文件末尾追加 —— Z 页位号散在整本书里，追加后新行全落在文件最后，
    # 整个文件就不再升序（数据仓库的约定是「文件内按主键升序」）。这里改成读全量、
    # 合并、排序后再整体写回，内容没变就不碰文件。
    plan: dict[str, dict[str, str]] = defaultdict(dict)
    for r in hz + [{"s": s, "d": d} for s, d in zmap.items()]:
        s, d = r["s"].upper(), r["d"].upper()
        if len(s) == 6:
            plan[s[:2]][s] = d
    conflicts = 0
    for prefix, rows in sorted(plan.items()):
        path = repo / "redirect" / f"{prefix}.ndjson"
        old = read_ndjson(path)
        merged = {str(r.get("s")).upper(): str(r.get("d")).upper() for r in old if r.get("s")}
        added = 0
        clash = 0
        for s, d in rows.items():
            cur = merged.get(s)
            if cur is None:
                merged[s] = d
                added += 1
            elif cur != d:
                clash += 1
        conflicts += clash
        body = "".join(
            json.dumps({"s": s, "d": merged[s]}, ensure_ascii=False, separators=(",", ":")) + "\n"
            for s in sorted(merged))
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if body != current:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(body, encoding="utf-8", newline="\n")
            tmp.replace(path)
        print(f"  {prefix}: +{added}，冲突 {clash}")
    if conflicts:
        print(f"冲突 {conflicts} 条已保留旧目标")


if __name__ == "__main__":
    main()
