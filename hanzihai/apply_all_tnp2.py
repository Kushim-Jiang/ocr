import collections
import glob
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


def write(path: Path, rows):
    # 按 s 升序写回（追加式写入会让新行落在末尾，破坏「文件内按主键升序」）
    rows = sorted(rows, key=lambda r: r.get("s", ""))
    path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
                    encoding="utf-8", newline="\n")


def upsert(path: Path, mapping):
    rows = read(path)
    have = {r["s"]: r for r in rows}
    n = 0
    for s, d in mapping.items():
        if s in have:
            if have[s]["d"] != d:
                have[s]["d"] = d
                n += 1
        else:
            rows.append({"s": s, "d": d})
            n += 1
    if n:
        write(path, rows)
    return n


# 同名来源被重复通过 → 取条目号最小的 ZI 作为终点
by_source = collections.defaultdict(list)
for s, z in approved:
    by_source[s].append(z)
source_target = {}
conflicts = []
for s, zs in by_source.items():
    zs = sorted(set(zs), key=lambda z: (cands[(s, z)]["entry"], z))
    source_target[s] = zs[0]
    for extra in zs[1:]:
        conflicts.append((s, zs[0], extra, "source 多终点，取小条目"))

# 多个来源保留不同旧终点 → ZI 只能选一个旧终点
zi_olds = collections.defaultdict(list)
for s, z in approved:
    old = cands[(s, z)]["existing_redirect"]
    if old and old != z:
        zi_olds[z].append((s, old))
zi_target = {}
for z, xs in zi_olds.items():
    olds = sorted({o for _, o in xs})
    pick = sorted(xs)[0][1]
    zi_target[z] = pick
    for s, o in xs:
        if o != pick:
            conflicts.append((s, z, o, f"ZI 旧终点冲突，取 {pick}"))

# 目标缺 char 补上
have_char = set()
for p in glob.glob(str(ROOT / "char" / "*.ndjson")):
    for line in open(p, encoding="utf-8"):
        if line.strip():
            have_char.add(json.loads(line)["id"])
add = collections.defaultdict(list)
for z in sorted(set(source_target.values())):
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
    merged = {r["id"]: r for r in read(p)}
    for r in rows:
        merged[r["id"]] = r
    write(p, sorted(merged.values(), key=lambda x: x["id"]))
    print("char", pref, "+", len(rows), "total", len(merged))

# 来源 → ZI
by_pref = collections.defaultdict(dict)
for s, z in source_target.items():
    by_pref[s[:2]][s] = z
for pref, mapping in sorted(by_pref.items()):
    print("redirect", pref, upsert(ROOT / "redirect" / f"{pref}.ndjson", mapping))

# ZI → 旧终点
by_zpref = collections.defaultdict(dict)
for z, d in zi_target.items():
    by_zpref[z[:2]][z] = d
for pref, mapping in sorted(by_zpref.items()):
    print("chain", pref, upsert(ROOT / "redirect" / f"{pref}.ndjson", mapping))

# 来源 IDS 修正
for pref, sid, ids in [
    ("TC", "TC2938", "⿰𠮥阝"),
    ("TJ", "TJ2831", "⿰亻⿳亠⿴〢二⿱冖寸"),
]:
    p = ROOT / "char" / f"{pref}.ndjson"
    rows = read(p)
    for r in rows:
        if r.get("id") == sid:
            r["i"] = ids
    write(p, rows)

with Path(r"D:\Github\ocr\hanzihai\data\tnp_conflicts.tsv").open("w", encoding="utf-8", newline="") as f:
    f.write("source\tchosen\tother\treason\n")
    for x in conflicts:
        f.write("\t".join(map(str, x)) + "\n")

print("approved", len(approved), "unique sources", len(source_target),
      "targets", len(set(source_target.values())), "chain", len(zi_target),
      "conflicts", len(conflicts))
