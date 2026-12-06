import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\Github\ocr\hanzihai")
from data import EntryStore

OUT = Path(r"D:\Github\ocr\hanzihai\data\tnp_candidates.json")
st = EntryStore()

links = {}
for line in open(r"D:\Github\ocr\hanzihai\data\links.ndjson", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        links[r["ziid"]] = r

red = {}
for p in glob.glob(r"D:\AtomGit\yedict-data\redirect\*.ndjson"):
    for line in open(p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            red[r.get("s")] = r.get("d")

zi = collections.defaultdict(list)
for z, a in st.annotations.items():
    if z.startswith(("ZI", "ZJ")) and a.get("ids"):
        zi[a["ids"].strip()].append((z, a))

rows = []
seen = set()
for pref in ["T", "N", "P"]:
    for p in glob.glob(rf"D:\AtomGit\yedict-data\char\{pref}*.ndjson"):
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            sid = r.get("id")
            ids = (r.get("i") or "").strip()
            if not sid or ids not in zi:
                continue
            for z, a in zi[ids]:
                key = (sid, z)
                if key in seen:
                    continue
                seen.add(key)
                single = a.get("source") != "ghzh"
                old = red.get(sid, "")
                target = (links.get(z) or {}).get("target") or {}
                e = st.by_ziid.get(z) or {}
                code = (e.get("code") or "").strip()
                zi_char = ""
                if code:
                    try:
                        zi_char = chr(int(code, 16))
                    except ValueError:
                        pass
                rows.append({
                    "source": sid,
                    "group": sid[0],
                    "source_char": r.get("z") or "",
                    "ids": ids,
                    "ziid": z,
                    "entry": a.get("entry") or e.get("entry") or 0,
                    "zi_char": zi_char,
                    "zi_ids": (st.annotations.get(z) or {}).get("ids") or "",
                    "confidence": "single" if single else "ghzh",
                    "existing_redirect": old,
                    "zi_target": target.get("ziid") or "",
                })

rows.sort(key=lambda x: (
    0 if (x["confidence"] == "single" and not x["existing_redirect"]) else 1,
    x["source"],
    x["ziid"],
))
OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("rows", len(rows),
      "recommended", sum(1 for r in rows if r["confidence"] == "single" and not r["existing_redirect"]),
      "single", sum(1 for r in rows if r["confidence"] == "single"),
      "->", OUT)
