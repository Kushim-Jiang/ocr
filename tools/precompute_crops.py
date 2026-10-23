"""Pre-extract component crops to a memory-mapped array.

Training read one PNG per crop, i.e. ~7 file opens per glyph per epoch, which
dominated the runtime.  Extracting once to a flat ``uint8`` memmap makes an
epoch a pure GPU pass.

Layout of ``<out>.npy``: (N, size, size) uint8, white background.
``<out>.labels.npy`` : (N,) int32 class id.
``<out>.json`` : class names, size, source split.

Usage::

    python -m tools.precompute_crops --split train --size 56 --max-crops 800000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids2img.layout import compute_frames
from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, IDSParseError, parse_node

GRID = 200.0


def leaf_units(ids: str) -> list[str]:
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


def _ink_trim(crop: Image.Image, margin: float = 0.06) -> Image.Image:
    """Trim white margins so the component fills the frame consistently.

    Layout boxes are rough and often leave a lot of empty space (or a sliver of
    a neighbouring stroke); normalising on the ink bounding box makes the same
    component look the same regardless of where the layout put it.
    """
    import numpy as np

    a = np.asarray(crop, dtype=np.uint8)
    mask = a < 200
    if not mask.any():
        return crop
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = y1 - y0, x1 - x0
    side = max(4, int(max(h, w) * (1 + 2 * margin)))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2

    # pad with white first so that a box near the edge never pulls in black
    pad = side
    big = Image.new("L", (crop.width + 2 * pad, crop.height + 2 * pad), 255)
    big.paste(crop, (pad, pad))
    box = (pad + cx - side // 2, pad + cy - side // 2, pad + cx + side // 2, pad + cy + side // 2)
    return big.crop(box)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--out-dir", default="temp/crops")
    ap.add_argument("--split", default="train", choices=["train", "extj"])
    ap.add_argument("--size", type=int, default=56)
    ap.add_argument("--max-crops", type=int, default=800000)
    ap.add_argument("--pad", type=float, default=0.08)
    ap.add_argument("--ink-trim", action="store_true", default=True)
    ap.add_argument("--no-ink-trim", dest="ink_trim", action="store_false")
    ap.add_argument("--classes", default=None, help="Reuse an existing class list (json)")
    args = ap.parse_args()

    root = Path(args.data_root)
    img_dir = root / "images"
    labels_file = args.labels
    if args.split == "extj":
        labels_file = "labels_extj.jsonl"

    rows = [json.loads(ln) for ln in (root / labels_file).read_text(encoding="utf-8").splitlines() if ln]
    rows_by_file = {e["file"]: e["ids"] for e in rows}
    if args.split == "extj":
        def is_extj(ch):
            return 0x323B0 <= ord(ch) <= 0x3347F

        rows = [e for e in rows if is_extj(e.get("composed", ""))]
    else:
        def is_extj(ch):
            return 0x323B0 <= ord(ch) <= 0x3347F

        rows = [e for e in rows if not is_extj(e.get("composed", ""))]

    # class list
    if args.classes:
        classes: list[str] = json.loads(Path(args.classes).read_text(encoding="utf-8"))["classes"]
    else:
        seen: dict[str, int] = {}
        classes = []
        for e in rows:
            for u in leaf_units(e["ids"]):
                if u not in seen:
                    seen[u] = len(classes)
                    classes.append(u)
    class_id = {u: i for i, u in enumerate(classes)}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split}_{args.size}"
    npy = out_dir / f"{tag}.npy"
    lpy = out_dir / f"{tag}.labels.npy"

    # First pass: count crops so the memmap can be sized exactly (or capped).
    plan = []
    total = 0
    for e in tqdm(rows, desc="plan"):
        try:
            units = leaf_units(e["ids"])
            frames = compute_frames(e["ids"])
        except (IDSParseError, KeyError, ValueError):
            continue
        if len(units) != len(frames):
            continue
        keep = [(u, f) for u, f in zip(units, frames) if u in class_id]
        if not keep:
            continue
        plan.append((e["file"], keep))
        total += len(keep)
        if args.max_crops and total >= args.max_crops:
            break

    n = min(total, args.max_crops) if args.max_crops else total
    print(f"glyphs {len(plan)}  crops {n}  classes {len(classes)}")

    arr = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(n, args.size, args.size))
    lab = np.lib.format.open_memmap(lpy, mode="w+", dtype=np.int32, shape=(n,))
    gpy = out_dir / f"{tag}.glyph.npy"
    gid = np.lib.format.open_memmap(gpy, mode="w+", dtype=np.int32, shape=(n,))
    glyph_table: list[dict] = []

    i = 0
    for file, keep in tqdm(plan, desc="extract"):
        if i >= n:
            break
        img = Image.open(img_dir / file).convert("L")
        scale = img.width / GRID
        gi = len(glyph_table)
        wrote = False
        for unit, fr in keep:
            if i >= n:
                break
            x, y, w, h = fr["x"], fr["y"], fr["w"], fr["h"]
            pad = args.pad * max(w, h)
            left = max(0.0, (x - pad) * scale)
            top = max(0.0, (y - pad) * scale)
            right = min(float(img.width), (x + w + pad) * scale)
            bottom = min(float(img.height), (y + h + pad) * scale)
            crop = img.crop((int(left), int(top), int(max(right, left + 1)), int(max(bottom, top + 1))))
            if args.ink_trim:
                crop = _ink_trim(crop)
            crop = crop.resize((args.size, args.size), Image.BILINEAR)
            arr[i] = np.asarray(crop, dtype=np.uint8)
            lab[i] = class_id[unit]
            gid[i] = gi
            wrote = True
            i += 1
        if wrote:
            glyph_table.append({"file": file, "ids": rows_by_file[file]})

    arr.flush()
    lab.flush()
    gid.flush()

    meta = {"classes": classes, "size": args.size, "n": int(n), "glyphs": glyph_table}
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {npy} ({n} crops), {lpy}, {gpy} ({len(glyph_table)} glyphs)")


if __name__ == "__main__":
    main()
