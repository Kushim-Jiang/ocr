"""Build the annotation worklist and glyph crops.

两种清单来源（`--source`）：

  nostructure  「缺结构」页里没有 ids 的记录（默认），清单直接取站点后端
               `_nostructure_lists()`，与 `/nostructure` 完全同源。
  wildcard     已有 ids、但里面带通配符（`？` / `?` / `⬚`，含 U 组 `{?n 参考字}`
               前缀）的真记录；有 goto/uz 的汇入壳不算。

字形来自数据仓库各组的 `sprites_<组>/manifest.ndjson`，按 need 里的字懒读清单，
只留命中项。

Output (default annotate/data/):
    items.json                  [{ziid, group, cp, radical, strokes, current, glyph, sheet, index}, ...]
    project.json                {"groups": [...], "label": ..., "mark": ..., "counts": {...}}
    glyphs/<ziid>.png           128x128 black-on-white crop

Usage:
    .venv\\Scripts\\python.exe annotate\\build_items.py --groups T,P
    .venv\\Scripts\\python.exe annotate\\build_items.py --source wildcard
    .venv\\Scripts\\python.exe annotate\\build_items.py --source wildcard --groups U
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import json
import os
import sys
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
SITE_DEFAULT = r"D:\AtomGit\yedict-site"
GROUP_LABEL = {"U": "U 组", "V": "V 组", "W": "W 组", "Z": "Z 组",
               "T": "T 组", "N": "N 组", "P": "P 组"}
WILD = ("？", "?", "⬚")
# 同组可能不止一个 sprite 目录（U 组另有 kx 表），按优先级排
SPRITE_ORDER = ["u", "kx", "w", "p", "n", "t", "v", "z"]


def cp_label(ziid: str) -> str:
    """卡片上那行小字：U/N 给码位，T 给 CNS 面-行-字，P 给旧站私有编码。"""
    g = ziid[0]
    if g == "U":
        return "U+%05X" % int(ziid[1:], 16)
    if g == "N":
        head, body = ziid[1], ziid[2:]
        if head == "G":  # 第 16 平面：N G + 低 4 位
            return "U+10%s" % body
        return "U+%05X" % int(head + body, 16) if len(head + body) == 5 else ""
    if g == "T" and len(ziid) == 6:
        return "CNS %s-%s-%s" % (ziid[1], ziid[2:4], ziid[4:6])
    if g == "P" and len(ziid) == 6:
        return "旧码 1" + ziid[1:]
    if g == "W":
        return "W-" + ziid[1] + " " + ziid[2:]
    if g == "Z" and len(ziid) == 6:
        try:
            sys.path.insert(0, SITE_DEFAULT)
            from backend.database import slot_of_ziid  # noqa: WPS433

            slot = slot_of_ziid(ziid)
            if slot:
                return "字海 p%d·%d" % (slot[0], slot[1])
        except Exception:
            pass
        return ""
    return ""


def load_shells(data: Path) -> set[str]:
    """汇入壳：redirect 的 s、books/zihai 的 t、cns 的 uz（与「缺结构」页同口径）。"""
    shells: set[str] = set()
    for p in glob.glob(str(data / "redirect" / "*.ndjson")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                shells.add(json.loads(line)["s"].upper())
    for p in glob.glob(str(data / "books" / "zihai" / "*.ndjson")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("t"):
                    shells.add((r.get("s") or "").upper())
    for p in glob.glob(str(data / "cns" / "*.ndjson")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("uz"):
                    shells.add((r.get("id") or "").upper())
    return shells


def wildcard_records(data: Path, groups: set[str]) -> list[dict]:
    """ids 里带通配符的真记录（含 U 组 `{?n 参考字}` 前缀写法）。"""
    shells = load_shells(data)
    out: list[dict] = []
    for p in sorted(glob.glob(str(data / "char" / "*.ndjson"))):
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            i = r.get("i") or ""
            if not any(w in i for w in WILD):
                continue
            z = r["id"].upper()
            if groups and z[0] not in groups:
                continue
            if z in shells:
                continue
            out.append({"ziid": z, "group": z[0], "current": i,
                        "radical": r.get("r") or "", "strokes": r.get("st") or 0})
    return out


def nostructure_records(site: Path, groups: list[str]) -> list[dict]:
    sys.path.insert(0, str(site))
    from backend import database as db  # noqa: E402

    db.load_all()
    lists = db._nostructure_lists()
    out: list[dict] = []
    for g in groups:
        for r in lists.get(g, []):
            out.append({"ziid": r["ziid"].upper(), "group": g, "current": "",
                        "radical": r.get("radical") or "", "strokes": r.get("stroke_total") or 0})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=r"D:\AtomGit\yedict-site", help="yedict-site checkout")
    ap.add_argument("--data", default=r"D:\AtomGit\yedict-data", help="yedict data checkout")
    ap.add_argument("--source", default="nostructure", choices=["nostructure", "wildcard"])
    ap.add_argument("--groups", default="", help="逗号分隔的组；nostructure 默认 T,P，wildcard 默认全部")
    ap.add_argument("--open-data", default=r"D:\AtomGit\open-data", help="open-data checkout（Z 组书影在这）")
    ap.add_argument("--out", default=str(REPO / "annotate" / "data"))
    args = ap.parse_args()

    site, data, out = Path(args.site), Path(args.data), Path(args.out)
    groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]
    if args.source == "nostructure":
        groups = groups or ["T", "P"]
        recs = nostructure_records(site, groups)
    else:
        recs = wildcard_records(data, set(groups))
        groups = sorted({r["group"] for r in recs})
    out.mkdir(parents=True, exist_ok=True)
    (out / "glyphs").mkdir(exist_ok=True)

    # 字形：按 SPRITE_ORDER 懒读各组清单，只留要用的字；
    # Z 组没在 yedict-data 里，书影在 open-data/zh1.0|zh1.1/sprites（键是 k，不是 id）
    want = {r["ziid"] for r in recs}
    glyph_of: dict[str, tuple[Path, dict]] = {}
    for suffix in SPRITE_ORDER:
        base = data / ("sprites_" + suffix)
        man = base / "manifest.ndjson"
        if not man.exists():
            continue
        with open(man, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                z = r.get("id")
                if z in want and z not in glyph_of:
                    glyph_of[z] = (base, r)
    if any(r["group"] == "Z" for r in recs):
        open_data = Path(args.open_data)
        for ds in ("zh1.0", "zh1.1"):  # zh1.0 画质好，先试它
            base = open_data / ds / "sprites"
            man = base / "manifest.ndjson"
            if not man.exists():
                continue
            with open(man, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    z = r.get("k")
                    if z in want and z not in glyph_of:
                        glyph_of[z] = (base, r)

    items: list[dict] = []
    missing: list[str] = []
    counts: collections.Counter = collections.Counter()
    sheets: dict[tuple[str, str], Image.Image] = {}
    for r in recs:
        z = r["ziid"]
        hit = glyph_of.get(z)
        if hit is None:
            missing.append(z)
            continue
        base, m = hit
        key = (str(base), m["sh"])
        if key not in sheets:
            sheets[key] = Image.open(base / "sheets" / m["sh"]).convert("L")
        crop = sheets[key].crop((m["x"], m["y"], m["x"] + m["w"], m["y"] + m["h"]))
        crop.save(out / "glyphs" / f"{z}.png")
        items.append({
            "ziid": z,
            "group": r["group"],
            "cp": cp_label(z),
            "radical": r["radical"],
            "strokes": r["strokes"],
            "current": r["current"],
            "glyph": f"glyphs/{z}.png",
            "sheet": m["sh"],
            "index": len(items),
        })
        counts[r["group"]] += 1

    (out / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.source == "wildcard":
        label, mark = "带？的 ids", "？"
    else:
        label, mark = " + ".join(GROUP_LABEL.get(g, g) for g in groups), "".join(groups)
    project = {
        "groups": groups,
        "label": label,
        "mark": mark,
        "source": args.source,
        "built_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "counts": dict(counts),
    }
    (out / "project.json").write_text(json.dumps(project, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{label}：记录 {len(recs)}  有字形 {len(items)}  缺字形 {len(missing)}  {dict(counts)}")
    if missing:
        print("  缺字形：", missing[:10])
    print(f"-> {out / 'items.json'}")
    print(f"-> {out / 'project.json'}")


if __name__ == "__main__":
    main()
