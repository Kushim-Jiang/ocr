#!/usr/bin/env python3
"""Materialise the first N Hanzihai book-scan entries as a labelled test set.

The entry order is the book order in ``open-data/hanzihai/hanzihai.ndjson``.
Every one of the first 20,000 entries has a yedict ``char.i`` label, so this
builds the 20k test set requested for the 2026-12-19/20 full-data experiment.
Gold labels keep the original yedict ``i`` string (including any ``{...}``
context metadata); the evaluator is expected to ignore context.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import OrderedDict
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
ATOM = Path(r"D:\AtomGit")
OPENDATA = ATOM / "open-data" / "hanzihai"
YEDICT = ATOM / "yedict-data"


def iter_ndjson(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def load_zi_records():
    recs = {}
    for fp in sorted(glob.glob(str(YEDICT / "char" / "ZI*.ndjson"))):
        for r in iter_ndjson(fp):
            recs[r["id"]] = r
    return recs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default=str(REPO / "temp" / "hanzihai_20k"))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    entries = [r for r in iter_ndjson(OPENDATA / "hanzihai.ndjson")][: args.n]
    recs = load_zi_records()
    manifest = {r["id"]: r for r in iter_ndjson(OPENDATA / "sprites" / "manifest.ndjson")}
    sheets_dir = OPENDATA / "sprites" / "sheets"

    labels = []
    missing_label = missing_image = 0
    cache: OrderedDict[str, Image.Image] = OrderedDict()
    for e in entries:
        ziid = e["ziid"]
        rec = recs.get(ziid)
        ids = (rec or {}).get("i")
        if not ids:
            missing_label += 1
            continue
        r = manifest.get(ziid)
        if not r or not r.get("sh"):
            missing_image += 1
            continue
        sh = r["sh"]
        im = cache.get(sh)
        if im is None:
            p = sheets_dir / sh
            if not p.exists():
                missing_image += 1
                continue
            im = Image.open(p).convert("L")
            cache[sh] = im
            if len(cache) > 8:
                cache.popitem(last=False)
        box = (int(r["x"]), int(r["y"]), int(r["x"]) + int(r["w"]), int(r["y"]) + int(r["h"]))
        crop = im.crop(box)
        name = f"{ziid}.png"
        crop.save(out / "images" / name, format="PNG", compress_level=1)
        labels.append({
            "file": f"images/{name}",
            "sn": e.get("entry", len(labels) + 1),
            "ref": ziid,
            "set": "hanzihai",
            "ids": ids,
            "ziid": ziid,
            "code": e.get("code", ""),
            "char": e.get("char", ""),
            "strokes": e.get("stroke_total"),
            "radical": e.get("radical", ""),
            "entry": e.get("entry"),
        })
    (out / "labels.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in labels) + "\n", encoding="utf-8")
    with_code = sum(1 for r in labels if r.get("code"))
    print(f"entries {len(entries)} -> labels {len(labels)} "
          f"(encoded {with_code}, unencoded {len(labels) - with_code}); "
          f"missing_label {missing_label}, missing_image {missing_image}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
