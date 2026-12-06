"""Build the small WOFF subsets the IDS text needs.

The IDS strings are full of rare Ext-B/C/D/E/F/I characters that the default
Windows UI stack does not cover (the browser then draws tofu boxes).  Instead of
bundling proprietary fonts, this script reads the fonts installed on this
machine, subsets each one to the characters it can supply, and writes the
subsets + a @font-face stylesheet into annotate/data/fonts/ (gitignored).

Characters are assigned in order: SimSun (IDC + common) -> SimSun-ExtB ->
SimSun-ExtG -> Microsoft YaHei (Kangxi radicals) -> TH-Tshyn (the last few
Ext-H/I leftovers, if the scratch pack is present).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TH = Path(r"D:\AtomGit\.scratch\thpack")

BASE_CHARS = [chr(c) for c in range(0x20, 0x7F)] + [chr(c) for c in range(0x2FF0, 0x3000)]

SOURCES = [
    ("simsun", Path(r"C:\Windows\Fonts\simsun.ttc"), 0),
    ("extb", Path(r"C:\Windows\Fonts\simsunb.ttf"), None),
    ("extg", Path(r"C:\Windows\Fonts\SimsunExtG.ttf"), None),
    ("yahei", Path(r"C:\Windows\Fonts\msyh.ttc"), 0),
    ("th2", TH / "TH-Tshyn-P2.ttf", None),
    ("th0", TH / "TH-Tshyn-P0.ttf", None),
    ("th1", TH / "TH-Tshyn-P1.ttf", None),
    ("th16", TH / "TH-Tshyn-P16.ttf", None),
]


def unicode_ranges(cps: set[int]) -> str:
    vals = sorted(cps)
    runs: list[tuple[int, int]] = []
    for cp in vals:
        if runs and cp == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], cp)
        else:
            runs.append((cp, cp))
    parts = []
    for a, b in runs:
        parts.append(f"U+{a:X}" if a == b else f"U+{a:X}-{b:X}")
    return ", ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=str(DATA / "predictions.json"))
    ap.add_argument("--out", default=str(DATA / "fonts"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    chars = set(BASE_CHARS)
    pred_path = Path(args.predictions)
    if pred_path.exists():
        pred = json.loads(pred_path.read_text(encoding="utf-8"))["items"]
        for r in pred.values():
            for s in (r.get("ours") or []) + (r.get("gs") or []):
                chars.update(s)
    # annotations may already contain hand-written leaves
    ann = DATA / "annotations.ndjson"
    if ann.exists():
        for line in ann.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chars.update(json.loads(line).get("ids") or "")

    need = {ord(c) for c in chars}
    faces: list[tuple[str, set[int]]] = []
    for name, path, index in SOURCES:
        if not need or not path.exists():
            continue
        font = TTFont(path, fontNumber=index) if index is not None else TTFont(path)
        cmap = font.getBestCmap() or {}
        take = {cp for cp in need if cp in cmap}
        if not take:
            font.close()
            continue
        opts = subset.Options()
        opts.flavor = "woff"
        opts.layout_features = []
        opts.name_IDs = ["*"]
        opts.notdef_outline = True
        sub = subset.Subsetter(options=opts)
        sub.populate(unicodes=sorted(take))
        sub.subset(font)
        font.flavor = "woff"
        font.save(out / f"{name}.woff")
        font.close()
        faces.append((name, take))
        need -= take
        print(f"{name:7s} {len(take):4d} chars -> {name}.woff")

    css = []
    for name, cps in faces:
        css.append(
            '@font-face{font-family:"IDSAnnot";font-style:normal;font-weight:400;'
            f'src:url("/fonts/{name}.woff") format("woff");'
            f"unicode-range:{unicode_ranges(cps)};}}"
        )
    (out / "fonts.css").write_text("\n".join(css) + "\n", encoding="utf-8")
    print(f"faces {len(faces)}  missing {len(need)}"
          + (": " + "".join(chr(cp) for cp in sorted(need)) if need else ""))
    print(f"-> {out / 'fonts.css'}")


if __name__ == "__main__":
    main()

