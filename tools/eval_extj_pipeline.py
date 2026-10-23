"""End-to-end Ext J evaluation of the compositional pipeline.

Pipeline under test (structure given by the IDS database for now):

    glyph image --(IDS layout)--> leaf boxes --(component CNN)--> leaf labels
                --(assemble)--> predicted IDS string

Reported
--------
leaf_acc   fraction of correctly classified component crops
glyph_acc  fraction of glyphs whose whole IDS string is reproduced exactly
           (= the real OCR accuracy; one wrong leaf loses the glyph)
rerank     glyph accuracy when the top-K leaf proposals are re-ranked by
           rendering the assembled IDS with a real font and comparing it to
           the input image (render-and-compare)

Usage::

    python -m tools.eval_extj_pipeline --ckpt checkpoints/component_cnn_full.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from torch.utils.data import DataLoader

from ids2img.layout import compute_frames
from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, parse_node
from tools.render_ids_font import render_ids_font, similarity
from tools.train_component_classifier import (
    ComponentCNN,
    CropDataset,
    build_items,
    is_extj,
    leaf_labels,
)


def assemble(ids: str, leaf_preds: dict[int, str]) -> str | None:
    """Rebuild the IDS string, substituting predicted labels at leaf positions."""
    try:
        node = parse_node(ids)
    except Exception:  # noqa: BLE001
        return None
    counter = {"i": 0}

    def walk(n):
        if isinstance(n, (IDSLeaf, IDSPrimitive)):
            idx = counter["i"]
            counter["i"] += 1
            return leaf_preds.get(idx, n.char if isinstance(n, IDSLeaf) else f"#({n.params})")
        if isinstance(n, IDSComposite):
            r = n.operator
            if n.bracket_param:
                r += f"[{n.bracket_param}]"
            return r + "".join(walk(c) for c in n.children)
        return str(n)

    return walk(node)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/component_cnn_full.pt")
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--samples", type=int, default=0, help="0 = all held-out glyphs")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--topk", type=int, default=4, help="Leaf proposals used for reranking")
    ap.add_argument("--font", default="temp/fonts/BabelStoneHan.ttf")
    ap.add_argument("--rerank-glyphs", type=int, default=300, help="0 disables reranking")
    ap.add_argument("--json", default="temp/extj_pipeline.json")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    root = Path(args.data_root)
    img_dir = root / "images"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    labels: list[str] = ck["labels"]
    label_id = {u: i for i, u in enumerate(labels)}
    size = ck.get("size", 56)

    rows = [json.loads(ln) for ln in (root / args.holdout_labels).read_text(encoding="utf-8").splitlines() if ln]
    if args.samples:
        rows = rows[: args.samples]
    items, _, _, skipped = build_items(rows, img_dir, set(labels), label_id)
    print(f"ExtJ glyphs {len(rows)}  crops {len(items)}  classes {len(labels)}  skipped {skipped}")

    model = ComponentCNN(len(labels))
    model.load_state_dict(ck["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    ds = CropDataset(items, img_dir, size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    leaf_ok = 0
    preds: list[list[int]] = []  # top-k per crop
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device)).float()
            top = logits.topk(args.topk, dim=-1).indices.cpu()
            preds.extend(top.tolist())
            leaf_ok += (top[:, 0] == y).sum().item()
    n = max(1, len(items))
    print(f"ExtJ leaf accuracy: {leaf_ok / n:.4f}  ({len(items)} crops)")

    # assemble per glyph (structure = oracle)
    by_glyph: dict[str, list[tuple[int, int, list[int]]]] = defaultdict(list)
    for item, top in zip(items, preds):
        file, leaf_idx, label, _box = item
        by_glyph[file].append((leaf_idx, label, top))
    for v in by_glyph.values():
        v.sort(key=lambda t: t[0])

    row_by_file = {e["file"]: e for e in rows}
    exact = 0
    for file, parts in by_glyph.items():
        gold = row_by_file[file]["ids"]
        pred = assemble(gold, {i: labels[t[0]] for i, _l, t in parts})
        if pred == gold:
            exact += 1
    n_glyph = max(1, len(by_glyph))
    print(f"ExtJ glyph accuracy (first-choice leaves): {exact / n_glyph:.4f}  ({len(by_glyph)} glyphs)")

    rerank = None
    if args.rerank_glyphs:
        # Render-and-compare over per-glyph leaf combinations (greedy: fix the
        # most uncertain leaf first), scored against the input image.
        import random

        files = list(by_glyph)
        random.Random(0).shuffle(files)
        files = files[: args.rerank_glyphs]
        ok = 0
        for file in files:
            parts = by_glyph[file]
            gold = row_by_file[file]["ids"]
            target = Image.open(img_dir / file).convert("L").resize((128, 128), Image.BILINEAR)

            # Candidate set: first choice, plus each single-leaf alternative.
            cands: list[dict[int, str]] = [{i: labels[t[0]] for i, _l, t in parts}]
            for i, _l, top in parts:
                for alt in top[1:3]:
                    c = {i: labels[t[0]] for i, _l, t in parts}
                    c[i] = labels[alt]
                    cands.append(c)

            best, best_s = None, -1.0
            for c in cands:
                ids = assemble(gold, c)
                img = render_ids_font(ids, args.font, 128) if ids else None
                if img is None:
                    continue
                s = similarity(target, img)
                if s > best_s:
                    best, best_s = c, s
            if best is not None and assemble(gold, best) == gold:
                ok += 1
        rerank = ok / max(1, len(files))
        print(f"ExtJ glyph accuracy (render-and-compare rerank, n={len(files)}): {rerank:.4f}")

    out = {
        "classes": len(labels),
        "extj_crops": len(items),
        "leaf_acc": round(leaf_ok / n, 4),
        "glyph_acc": round(exact / n_glyph, 4),
        "glyph_acc_rerank": round(rerank, 4) if rerank is not None else None,
    }
    Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
