"""Cache the ids.zi.tools lv1/lv2 forms of every IDS string the page shows.

ids.zi.tools answers an IDS string with `ids012`:
    ids012[0]  the string with component dots marked   (lv0)
    ids012[1]  sub-structures folded into whole characters (lv1)
    ids012[2]  the whole thing folded into one character if it is one (lv2)

Two model outputs that look different are often the same character/结构 at lv1
(`⿰亻⿱屮虫` → `⿰亻𧈪`), so the annotator compares candidates at that level
instead of by byte equality.

Usage:
    .venv\\Scripts\\python.exe annotate\\lv_cache.py            # update cache
    .venv\\Scripts\\python.exe annotate\\lv_cache.py --offline  # report gaps only
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SERVICE = "http://ids.zi.tools/json"


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_batch(batch: list[str], cache: dict, bad: list[str]) -> None:
    body = json.dumps({"ids": batch}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(SERVICE, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        if len(batch) == 1:
            bad.append(batch[0])
            cache[batch[0]] = {"lv1": None, "lv2": None, "error": True}
            return
        mid = len(batch) // 2
        fetch_batch(batch[:mid], cache, bad)
        fetch_batch(batch[mid:], cache, bad)
        return
    ids = data.get("ids") or {}
    ids012 = data.get("ids012") or {}
    for k in batch:
        seq = ids012.get(k) or []
        cache[k] = {
            "lv1": seq[1] if len(seq) > 1 else None,
            "lv2": seq[2] if len(seq) > 2 else None,
            "folded": ids.get(k),
        }


def strings_of(*paths: Path, top_only: bool = False) -> list[str]:
    """All IDS strings the page can show: predictions + saved annotations.

    top_only=True 时只取每边的 top-1（大清单能省掉 80% 的查询量）。
    """
    out: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        if p.name == "predictions.json":
            data = json.loads(p.read_text(encoding="utf-8")).get("items") or {}
            for row in data.values():
                for kind in ("ours", "gs", "proposal"):
                    v = row.get(kind)
                    if isinstance(v, str):
                        out.append(v)
                    elif isinstance(v, list):
                        for i, c in enumerate(v):
                            if top_only and i > 0:
                                break
                            out.append(c if isinstance(c, str) else (c.get("ids") or ""))
        else:  # annotations.ndjson
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.append(json.loads(line).get("ids") or "")
    return list(dict.fromkeys(s for s in out if s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--cache", default="")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--top-only", action="store_true", help="只查每边的 top-1（大清单用）")
    args = ap.parse_args()

    data = Path(args.data)
    cache_path = Path(args.cache) if args.cache else data / "lv_cache.json"
    cache = load(cache_path)

    need = strings_of(data / "predictions.json", data / "annotations.ndjson", top_only=args.top_only)
    todo = [s for s in need if s not in cache or (cache[s].get("error"))]
    print(f"strings {len(need)}  cached {len(need) - len(todo)}  new {len(todo)}")
    bad: list[str] = []
    if todo and not args.offline:
        for i in range(0, len(todo), 100):
            fetch_batch(todo[i:i + 100], cache, bad)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"fetched {len(todo) - len(bad)}  failed {len(bad)}"
              + (f" (e.g. {bad[:3]})" if bad else ""))
    elif todo:
        print("offline: 未取到的写法按「不折叠」处理")

    got = sum(1 for s in need if (cache.get(s) or {}).get("lv1"))
    changed = sum(1 for s in need if (cache.get(s) or {}).get("lv1") not in (None, s))
    print(f"lv1 resolved {got}/{len(need)}  lv1 != surface {changed}")
    print(f"-> {cache_path}")


if __name__ == "__main__":
    main()
