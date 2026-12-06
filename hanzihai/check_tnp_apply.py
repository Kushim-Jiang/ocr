import collections
import glob
import json
from pathlib import Path

ROOT = Path(r"D:\AtomGit\yedict-data")
CAND = json.loads(Path(r"D:\Github\ocr\hanzihai\data\tnp_candidates.json").read_text(encoding="utf-8"))
cands = {(r["source"], r["ziid"]): r for r in CAND}
latest = {}
for line in Path(r"D:\Github\ocr\hanzihai\data\tnp_review.ndjson").read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        latest[(r["source"], r["ziid"])] = r["decision"]
approved = [k for k, v in latest.items() if v == "approve"]

red = {}
for p in glob.glob(str(ROOT / "redirect" / "*.ndjson")):
    for line in open(p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            red[r["s"]] = r["d"]

char = set()
for p in glob.glob(str(ROOT / "char" / "*.ndjson")):
    for line in open(p, encoding="utf-8"):
        if line.strip():
            char.add(json.loads(line)["id"])

missing = sorted({z for s, z in approved if z not in char})
bad_chain = []
for s, z in approved:
    old = cands[(s, z)]["existing_redirect"]
    if red.get(s) != z:
        bad_chain.append((s, z, "source", red.get(s)))
    if old and old != z and red.get(z) != old:
        bad_chain.append((s, z, "zi", red.get(z), old))

# cycles
cycles = []
for s, z in approved:
    seen, cur = [], s
    for _ in range(12):
        if cur in seen:
            cycles.append(seen + [cur])
            break
        seen.append(cur)
        nxt = red.get(cur)
        if not nxt:
            break
        cur = nxt

print("approved", len(approved))
print("targets", len({z for s, z in approved}), "missing char", len(missing), missing[:10])
print("bad chain", len(bad_chain), bad_chain[:10])
print("cycles", len(cycles), cycles[:3])
print("TJ3E55", red.get("TJ3E55"), "ZJ36D5", red.get("ZJ36D5"))
print("ZI char", sum(1 for x in char if x.startswith("ZI")), "ZJ char", sum(1 for x in char if x.startswith("ZJ")))
