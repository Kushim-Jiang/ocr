import json
from pathlib import Path

ROOT = Path(r"D:\AtomGit\yedict-data\redirect")
cands = {
    (r["source"], r["ziid"]): r
    for r in json.loads(Path(r"D:\Github\ocr\hanzihai\data\tnp_candidates.json").read_text(encoding="utf-8"))
}
decisions = {}
for line in Path(r"D:\Github\ocr\hanzihai\data\tnp_review.ndjson").read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        decisions[(r["source"], r["ziid"])] = r["decision"]

approved = sorted(k for k, v in decisions.items() if v == "approve")
by_file = {}
for source, ziid in approved:
    by_file.setdefault(source[:2], {})[source] = ziid

for prefix, mapping in sorted(by_file.items()):
    p = ROOT / f"{prefix}.ndjson"
    rows = []
    if p.exists():
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    have = {r.get("s"): r for r in rows}
    added = replaced = 0
    for source, ziid in mapping.items():
        if source in have:
            if have[source].get("d") != ziid:
                have[source]["d"] = ziid
                replaced += 1
        else:
            rows.append({"s": source, "d": ziid})
            added += 1
    p.write_text(
        "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
        encoding="utf-8", newline="\n")
    print(prefix, "added", added, "replaced", replaced)
print("total approved", len(approved))
