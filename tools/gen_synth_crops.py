"""Generate a synthetic crop dataset from GlyphWiki, in the memmap format.

Supervision here is exact by construction: we place each part ourselves, so the
crop contains exactly that part and the box is known.  That removes the label
noise which capped the real-data classifier (overfit test plateaued at 87%).

Output matches what ``tools/train_comp_fast`` / ``tools/train_ctx`` expect:

    <tag>.npy            (N, S, S) uint8 crops
    <tag>.labels.npy     (N,) int32 class id
    <tag>.glyph.npy      (N,) int32 glyph index
    <tag>.boxes.npy      (N, 4) float32 box in [0,1]
    <tag>.glyphimgs.npy  (G, S, S) uint8 composed glyph images
    <tag>.json           classes + glyph table

Usage::

    python -m tools.gen_synth_crops --glyphs 40000 --size 72 --out-dir temp/crops_synth
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids2img.layout import compute_frames
from idsparser.parser import IDSComposite, IDSLeaf, IDSParseError, IDSPrimitive, parse_node
from tools.synth_glyphs import Frame, Synthesizer

EXTJ = (0x323B0, 0x3347F)


def units_of(ids: str) -> list[str]:
    out: list[str] = []

    def walk(n):
        if isinstance(n, IDSLeaf):
            out.append(n.char)
        elif isinstance(n, IDSComposite):
            for c in n.children:
                walk(c)
        elif isinstance(n, IDSPrimitive):
            out.append(f"#({n.params})")

    walk(parse_node(ids))
    return out


def natural_bboxes(data_file: str | Path = "temp/17.0.0.txt") -> dict[str, tuple[float, float]]:
    """Natural ink bbox of every character, from its codechart SVG path.

    ``compute_frames`` can proportion sibling boxes by these instead of by
    stroke counts, which makes a composed glyph look far more like a real one.
    """
    import re

    out: dict[str, tuple[float, float]] = {}
    for line in Path(data_file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        stem = parts[0].strip()
        if stem.endswith(".png"):
            stem = stem[:-4]
        ch = stem.rsplit("_", 1)[0] if "_" in stem else stem
        if not ch or ch in out:
            continue
        nums = [float(x) for x in re.findall(r"[-+]?\d+\.?\d*", parts[1])]
        if len(nums) < 4:
            continue
        xs, ys = nums[0::2], nums[1::2]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if w > 0 and h > 0:
            out[ch] = (w, h)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--classes", default="temp/crops_bal72/train_72.json")
    ap.add_argument("--out-dir", default="temp/crops_synth")
    ap.add_argument("--size", type=int, default=72)
    ap.add_argument("--glyphs", type=int, default=40000)
    ap.add_argument("--max-crops", type=int, default=700000)
    ap.add_argument("--jitter", type=float, default=0.06)
    ap.add_argument("--margin", type=float, default=0.12,
                    help="Crop margin around the box, must match align_crops so that synthetic "
                         "crops have the same part-to-frame ratio as real ones")
    ap.add_argument("--source", default="kage", choices=["kage", "svg"],
                    help="svg = render parts from the codechart SVG paths (same style as the test images)")
    ap.add_argument("--variant", default="", help="Style variant to render parts in, when --source svg")
    ap.add_argument("--bbox-layout", action="store_true", default=True,
                    help="Proportion sibling boxes by the parts' natural ink bbox instead of stroke counts")
    ap.add_argument("--no-bbox-layout", dest="bbox_layout", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    classes: list[str] = json.loads(Path(args.classes).read_text(encoding="utf-8"))["classes"]
    class_id = {u: i for i, u in enumerate(classes)}

    rows = [
        json.loads(ln)
        for ln in (Path(args.root) / args.labels).read_text(encoding="utf-8").splitlines()
        if ln
    ]
    # Never synthesise the held-out block: it is the test set.
    rows = [e for e in rows if e.get("ids") and e.get("composed")
            and not (EXTJ[0] <= ord(e["composed"][0]) <= EXTJ[1])]
    # One glyph per character keeps the composition distribution broad.
    seen: set[str] = set()
    uniq = []
    for e in rows:
        if e["composed"] in seen:
            continue
        seen.add(e["composed"])
        uniq.append(e)
    rng = random.Random(args.seed)
    rng.shuffle(uniq)
    uniq = uniq[: args.glyphs]
    print(f"{len(uniq)} source characters/structures, {len(classes)} classes")

    syn = Synthesizer(source=args.source, variant=args.variant)
    bbox_map = natural_bboxes() if args.bbox_layout else None
    if bbox_map is not None:
        print(f"{len(bbox_map)} natural bboxes for layout")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"train_{args.size}"
    S = args.size

    # plan
    plan = []
    total = 0
    for e in tqdm(uniq, desc="plan", leave=False):
        try:
            units = units_of(e["ids"])
            frames = compute_frames(e["ids"], bbox_map=bbox_map)
        except (IDSParseError, KeyError, ValueError):
            continue
        if len(units) != len(frames):
            continue
        keep = [u for u in units if u in class_id]
        if len(keep) != len(units) or not keep:
            continue
        plan.append((e["ids"], units, [Frame(f["x"], f["y"], f["w"], f["h"]) for f in frames]))
        total += len(units)
        if total >= args.max_crops:
            break

    n = min(total, args.max_crops)
    print(f"{len(plan)} structures -> up to {n} crops")

    arr = np.lib.format.open_memmap(out_dir / f"{tag}.npy", mode="w+", dtype=np.uint8, shape=(n, S, S))
    lab = np.lib.format.open_memmap(out_dir / f"{tag}.labels.npy", mode="w+", dtype=np.int32, shape=(n,))
    gid = np.lib.format.open_memmap(out_dir / f"{tag}.glyph.npy", mode="w+", dtype=np.int32, shape=(n,))
    boxes = np.lib.format.open_memmap(out_dir / f"{tag}.boxes.npy", mode="w+", dtype=np.float32, shape=(n, 4))

    glyph_table: list[dict] = []
    glyph_imgs: list[np.ndarray] = []
    i = 0
    for ids, units, frames in tqdm(plan, desc="compose", leave=False):
        if i >= n:
            break
        res = syn.compose(units, frames, out_size=S, jitter=args.jitter, rng=rng)
        if res is None:
            continue
        canvas, bx = res
        gi = len(glyph_table)
        glyph_table.append({"ids": ids, "units": units})
        glyph_imgs.append(canvas)
        for k, (unit, b) in enumerate(zip(units, bx)):
            if i >= n:
                break
            if b[2] <= 0 or b[3] <= 0:
                continue
            x0 = int(round(b[0] * S))
            y0 = int(round(b[1] * S))
            w = max(1, int(round(b[2] * S)))
            h = max(1, int(round(b[3] * S)))
            # Match align_crops exactly: square window centred on the box, side =
            # max(w, h) * (1 + 2*margin).  Without this the part fills the whole
            # crop and the model learns a completely different scale statistic
            # (synthetic trained that way scored 0.13 on real Ext J).
            side = int(round(max(w, h) * (1 + 2 * args.margin)))
            cx, cy = x0 + w / 2, y0 + h / 2
            sx0, sy0 = int(round(cx - side / 2)), int(round(cy - side / 2))
            pad = side  # padding so a box at the edge never pulls in black
            big = np.full((S + 2 * pad, S + 2 * pad), 255, dtype=np.uint8)
            big[pad : pad + S, pad : pad + S] = canvas
            crop = big[sy0 + pad : sy0 + pad + side, sx0 + pad : sx0 + pad + side]
            if crop.size == 0:
                continue
            from PIL import Image

            crop = np.asarray(Image.fromarray(crop).resize((S, S), Image.BILINEAR), dtype=np.uint8)
            arr[i] = crop
            lab[i] = class_id[unit]
            gid[i] = gi
            boxes[i] = b
            i += 1

    for a in (arr, lab, gid, boxes):
        a.flush()
    np.save(out_dir / f"{tag}.glyphimgs.npy", np.stack(glyph_imgs))
    meta = {"classes": classes, "size": S, "n": int(i), "glyphs": glyph_table}
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {i} crops from {len(glyph_table)} structures; renderer misses {syn.misses}")


if __name__ == "__main__":
    main()
