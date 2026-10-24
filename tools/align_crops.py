"""Align component crops by template matching against the real image gallery.

The heuristic IDS layout puts each component in a box, but the boxes are rough:
for enclosure operators (⿸ ⿵ …) a child box overlaps its siblings, so a crop
often contains parts of another component.  That is label noise — an overfit
test on 20k crops plateaus at 87%, i.e. identical-looking crops carry
different labels.

Fix: localise every component by matching its **own standalone glyph image**
(taken from the dataset, same variant/style) inside the search window given by
the layout.  The crop then really contains the component.

Usage::

    python -m tools.align_crops --split train --max-crops 800000 --size 56
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ids2img.layout import compute_frames
from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, IDSParseError, parse_node

GRID = 200.0
SEARCH = 64  # glyph resolution used for the search
SCALES = (0.40, 0.55, 0.70)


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


def variant_of(file: str) -> str:
    stem = file[:-4] if file.endswith(".png") else file
    if "_" in stem:
        return stem.rsplit("_", 1)[1]
    return ""


def char_of(file: str) -> str:
    stem = file[:-4] if file.endswith(".png") else file
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def load_gray(path: Path, size: int) -> torch.Tensor | None:
    try:
        img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    except Exception:  # noqa: BLE001
        return None
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).float().view(size, size)
    return (255.0 - t) / 255.0


def ncc_map(glyph: torch.Tensor, tpl: torch.Tensor) -> torch.Tensor:
    """Normalised cross-correlation map (valid positions)."""
    g = glyph - glyph.mean()
    t = tpl - tpl.mean()
    tn = t.norm().clamp(min=1e-6)
    # local mean/var via box filter
    k = torch.ones_like(t)
    ksum = F.conv2d(g[None, None], k[None, None]).squeeze()
    ksum2 = F.conv2d((g * g)[None, None], k[None, None]).squeeze()
    n = t.numel()
    local_mean = ksum / n
    var = (ksum2 / n - local_mean * local_mean).clamp(min=1e-8)
    num = F.conv2d(g[None, None], t[None, None]).squeeze()
    return num / (torch.sqrt(var) * tn * n)


def match_component(
    glyph: torch.Tensor,
    templates: list[torch.Tensor],
    window: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    """Best (cx, cy, side) in SEARCH coordinates.

    Searches the whole glyph but biases towards the layout box with a Gaussian
    prior, so a slightly wrong box still resolves correctly while a template
    that simply does not fit anywhere does not hijack the match.
    """
    x, y, w, h = window
    cx_box, cy_box = x + w / 2.0, y + h / 2.0
    sigma = max(6.0, 0.75 * max(w, h))
    best = None
    best_s = -2.0
    gh, gw = glyph.shape
    for tpl in templates:
        th, tw = tpl.shape
        if th >= gh or tw >= gw:
            continue
        m = ncc_map(glyph, tpl)  # (gh-th+1, gw-tw+1)
        ys = torch.arange(m.shape[0], dtype=torch.float32) + th / 2.0
        xs = torch.arange(m.shape[1], dtype=torch.float32) + tw / 2.0
        prior = torch.exp(
            -(((xs - cx_box) ** 2)[None, :] + ((ys - cy_box) ** 2)[:, None]) / (2 * sigma * sigma)
        )
        score = m * prior
        v, idx = score.reshape(-1).max(0)
        if float(v) > best_s:
            best_s = float(v)
            j = int(idx) % score.shape[1]
            i = int(idx) // score.shape[1]
            best = (float(xs[j]), float(ys[i]), float(max(tw, th)))
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--img-dir", default="", help="Override the image directory (e.g. data_hi/images)")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--out-dir", default="temp/crops_aligned")
    ap.add_argument("--split", default="train", choices=["train", "extj"])
    ap.add_argument("--size", type=int, default=56)
    ap.add_argument("--max-crops", type=int, default=800000)
    ap.add_argument("--margin", type=float, default=0.12)
    ap.add_argument("--classes", default=None)
    ap.add_argument(
        "--per-variant-cap",
        type=int,
        default=0,
        help="Take at most N glyphs per style variant. Rare variants are then "
        "not swamped by the dominant ones (Ext J is 43%% B+V, the training "
        "blocks only 6%%).",
    )
    args = ap.parse_args()

    root = Path(args.data_root)
    img_dir = Path(args.img_dir) if args.img_dir else root / "images"
    labels_file = "labels_extj.jsonl" if args.split == "extj" else args.labels
    rows = [json.loads(ln) for ln in (root / labels_file).read_text(encoding="utf-8").splitlines() if ln]
    rows_by_file = {e["file"]: e["ids"] for e in rows}

    def is_extj(ch: str) -> bool:
        return 0x323B0 <= ord(ch) <= 0x3347F

    rows = [e for e in rows if is_extj(e.get("composed", "")) == (args.split == "extj")]

    if args.per_variant_cap:
        import random
        from collections import Counter, defaultdict

        buckets: dict[str, list[dict]] = defaultdict(list)
        for e in rows:
            buckets[variant_of(e["file"])].append(e)
        rng = random.Random(0)
        kept = []
        for v, group in sorted(buckets.items()):
            rng.shuffle(group)
            kept.extend(group[: args.per_variant_cap])
            print(f"  variant {v or '-':3s} {len(group):6d} -> {min(len(group), args.per_variant_cap):6d}")
        rows = kept
        print(f"variant-balanced: {len(rows)} glyphs")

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

    # template cache: (unit, variant) -> list of tensors at the search scales
    tc: dict[tuple[str, str], list[torch.Tensor]] = {}
    missing_tpl = 0

    def templates_for(unit: str, variant: str) -> list[torch.Tensor]:
        nonlocal missing_tpl
        key = (unit, variant)
        if key in tc:
            return tc[key]
        out: list[torch.Tensor] = []
        if unit.startswith("#("):
            # A stroke primitive has no glyph of its own, but the stroke
            # character itself (一 丨 丿 …) exists as a standalone image.
            from tools.decompose_strokes import _CODE_TO_STROKE

            content = unit[2:-1]
            code = ""
            for tok in content.replace("-", " ").split():
                if tok in _CODE_TO_STROKE:
                    code = tok
                    break
            ch = _CODE_TO_STROKE.get(code, "")
            if not ch:
                tc[key] = []
                missing_tpl += 1
                return []
            cands = [img_dir / f"{ch}_{variant}.png"] if variant else []
            cands += [img_dir / f"{ch}_G.png", img_dir / f"{ch}_T.png", img_dir / f"{ch}_H.png"]
        else:
            cands = [img_dir / f"{unit}_{variant}.png"] if variant else []
            cands += [img_dir / f"{unit}_G.png", img_dir / f"{unit}_H.png", img_dir / f"{unit}_T.png"]
            # Ext J / rare variants often have no same-variant component image;
            # fall back to whatever variant exists instead of skipping alignment.
            for p in sorted(img_dir.glob(f"{unit}_*.png")):
                cands.append(p)
                if len(cands) > 8:
                    break
        for p in cands:
            if not p.exists():
                continue
            base = load_gray(p, SEARCH)
            if base is None:
                continue
            for s in SCALES:
                n = max(6, int(SEARCH * s))
                out.append(F.interpolate(base[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0])
            break
        if not out:
            missing_tpl += 1
        tc[key] = out
        return out

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split}_{args.size}"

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
        if keep:
            plan.append((e["file"], keep))
            total += len(keep)
        if args.max_crops and total >= args.max_crops:
            break

    n = min(total, args.max_crops) if args.max_crops else total
    print(f"glyphs {len(plan)}  crops {n}  classes {len(classes)}")

    arr = np.lib.format.open_memmap(
        out_dir / f"{tag}.npy", mode="w+", dtype=np.uint8, shape=(n, args.size, args.size)
    )
    lab = np.lib.format.open_memmap(out_dir / f"{tag}.labels.npy", mode="w+", dtype=np.int32, shape=(n,))
    gid = np.lib.format.open_memmap(out_dir / f"{tag}.glyph.npy", mode="w+", dtype=np.int32, shape=(n,))
    glyph_table: list[dict] = []

    i = 0
    aligned = 0
    for file, keep in tqdm(plan, desc="align"):
        if i >= n:
            break
        img = Image.open(img_dir / file).convert("L")
        scale = img.width / GRID
        small = img.resize((SEARCH, SEARCH), Image.BILINEAR)
        g = (255.0 - torch.frombuffer(bytearray(small.tobytes()), dtype=torch.uint8).float().view(SEARCH, SEARCH)) / 255.0
        variant = variant_of(file)
        gi = len(glyph_table)
        wrote = False
        for unit, fr in keep:
            if i >= n:
                break
            tpls = templates_for(unit, variant)
            m = match_component(g, tpls, (fr["x"] * SEARCH / GRID, fr["y"] * SEARCH / GRID,
                                         fr["w"] * SEARCH / GRID, fr["h"] * SEARCH / GRID)) if tpls else None
            if m is not None:
                cx, cy, side = m
                side *= 1 + 2 * args.margin
                sx = img.width / SEARCH
                box = ((cx - side / 2) * sx, (cy - side / 2) * sx, (cx + side / 2) * sx, (cy + side / 2) * sx)
                aligned += 1
            else:
                pad = 0.08 * max(fr["w"], fr["h"])
                box = ((fr["x"] - pad) * scale, (fr["y"] - pad) * scale,
                       (fr["x"] + fr["w"] + pad) * scale, (fr["y"] + fr["h"] + pad) * scale)
            canvas = Image.new("L", (img.width, img.height), 255)
            canvas.paste(img, (0, 0))
            l, t, r, b = box
            l, t = max(0, l), max(0, t)
            r, b = min(img.width, r), min(img.height, b)
            if r - l < 2 or b - t < 2:
                l, t, r, b = 0, 0, img.width, img.height
            crop = canvas.crop((int(l), int(t), int(r), int(b))).resize((args.size, args.size), Image.BILINEAR)
            arr[i] = np.asarray(crop, dtype=np.uint8)
            lab[i] = class_id[unit]
            gid[i] = gi
            wrote = True
            i += 1
        if wrote:
            glyph_table.append({"file": file, "ids": rows_by_file[file]})

    for a in (arr, lab, gid):
        a.flush()
    meta = {"classes": classes, "size": args.size, "n": int(n), "glyphs": glyph_table}
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {n} crops ({aligned} template-aligned, {missing_tpl} units without a template)")


if __name__ == "__main__":
    main()
