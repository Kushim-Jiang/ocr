import collections
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\AtomGit\yedict-data")
REVIEW = Path(r"D:\Github\ocr\hanzihai\data\tnp_review.ndjson")
CAND = Path(r"D:\Github\ocr\hanzihai\data\tnp_candidates.json")

sys.path.insert(0, r"D:\Github\ocr\hanzihai")
from data import EntryStore

st = EntryStore()
cands = {(r["source"], r["ziid"]): r for r in json.loads(CAND.read_text(encoding="utf-8"))}
latest = {}
for line in REVIEW.read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        latest[(r["source"], r["ziid"])] = r["decision"]
approved = [k for k, v in latest.items() if v == "approve"]


def read(path: Path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def upsert_redirect(path: Path, mapping: dict[str, str]):
    rows = read(path)
    have = {r.get("s"): r for r in rows}
    changed = 0
    for s, d in mapping.items():
        if s in have:
            if have[s].get("d") != d:
                have[s]["d"] = d
                changed += 1
        else:
            rows.append({"s": s, "d": d})
            changed += 1
    if changed:
        # 按 s 升序写回（直接追加会让新行落在文件末尾，破坏「文件内按主键升序」）
        rows.sort(key=lambda r: r.get("s", ""))
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
            encoding="utf-8", newline="\n")
    return changed


# 来源字 IDS 修正（用户指定）
for pref, sid, ids in [
    ("TC", "TC2938", "⿰𠮥阝"),
    ("TJ", "TJ2831", "⿰亻⿳亠⿴〢二⿱冖寸"),
]:
    p = ROOT / "char" / f"{pref}.ndjson"
    rows = read(p)
    hit = 0
    for r in rows:
        if r.get("id") == sid:
            r["i"] = ids
            hit += 1
    if hit:
        p.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
                     encoding="utf-8", newline="\n")
    print("ids", sid, "updated", hit)

# 目标 ZI/ZJ 缺 char 的补上
have_char = set()
for p in (ROOT / "char").glob("ZI.ndjson"):
    have_char |= {r["id"] for r in read(p)}
for p in (ROOT / "char").glob("ZJ.ndjson"):
    have_char |= {r["id"] for r in read(p)}
add = collections.defaultdict(list)
for (s, z) in approved:
    if z in have_char:
        continue
    e = st.by_ziid.get(z) or {}
    a = st.annotations.get(z) or {}
    code = (e.get("code") or "").strip()
    ch = ""
    if code:
        try:
            ch = chr(int(code, 16))
        except ValueError:
            pass
    row = {"id": z}
    if ch:
        row["z"] = ch
    if e.get("radical"):
        row["r"] = e["radical"]
    if e.get("strokes"):
        row["st"] = int(e["strokes"])
    if a.get("ids"):
        row["i"] = a["ids"]
    row["o"] = 230000 + int(a.get("entry") or e.get("entry") or 0)
    row["sn"] = "《汉字海》"
    add[z[:2]].append(row)
    have_char.add(z)
for pref, rows in add.items():
    p = ROOT / "char" / f"{pref}.ndjson"
    old = read(p)
    merged = {r["id"]: r for r in old}
    for r in rows:
        merged[r["id"]] = r
    p.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                         for r in sorted(merged.values(), key=lambda x: x["id"])),
                 encoding="utf-8", newline="\n")
    print("char", pref, "+", len(rows), "total", len(merged))

# 来源 → ZI，以及需要保留旧终点的 ZI → 旧目标
by_source = collections.defaultdict(dict)
by_zi = collections.defaultdict(dict)
chains = 0
for (s, z) in approved:
    c = cands[(s, z)]
    by_source[s[:2]][s] = z
    old = c["existing_redirect"]
    if old and old != z:
        by_zi[z[:2]][z] = old
        chains += 1
for pref, mapping in sorted(by_source.items()):
    n = upsert_redirect(ROOT / "redirect" / f"{pref}.ndjson", mapping)
    print("redirect", pref, "changed", n)
for pref, mapping in sorted(by_zi.items()):
    n = upsert_redirect(ROOT / "redirect" / f"{pref}.ndjson", mapping)
    print("chain", pref, "to old", n)

print("approved", len(approved), "added char", sum(len(v) for v in add.values()),
      "chain overrides", chains)
