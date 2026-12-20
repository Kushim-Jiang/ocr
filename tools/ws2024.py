"""IRG WS2024 as a zero-shot test set: 4,674 characters no model here has seen.

Why this set exists
-------------------
The Ext J holdout is not an unseen-character benchmark: every one of its 4,298
characters also occurs in training (``tools/exposure_audit.py`` prints it), so a
score there measures component recall and arrangement, not generalisation to a
new glyph.  IRG WS2024 is the opposite: 4,674 submissions that entered Unicode
after every character in this repo's training data, each with

* an official IDS from the IRG review database (``current-database.sqlite3``),
* a reviewed IDS from the zi.tools ``ws2024.json`` table, written in the same
  enhanced-IDS dialect the model was trained on (stroke programs, bracket
  parameters), indexed 1..4674 by the code-chart serial number ``sn``,
* an official glyph in ``ws2024-fonts`` as a TTF, addressed by a private-use
  code point that ``ws2024-data`` maps to each submission reference.

The font is the test image: rendering the submitted glyph at the measured
0.708 frame coverage (``tools.gen_font_glyphs``) puts it on the same scale as
every training raster, and nothing about that glyph shape was in training.

The label dialect is why the zi.tools table, not the raw attribute text, is the
gold: the attribute IDS is character-level (``⿰扌青``) while this model emits
resolved IDS (``⿰⿻⿻#(Sg)一#(T)…``).  Scoring one against the other measures the
dialect, not the reader: on a 23-row probe, identical predictions score 4/23
against the attribute text and 16/23 against the zi.tools writing.  What differs
between the two coverages is notation, not structure -- 4,192 of 4,674 strings
are byte-identical, and the rest replace informal placeholders (``㇯``, ``&S2-01;``)
with the primitive/bracket spelling the model already writes.

Suffixes are ignored in the equivalence test
--------------------------------------------
The gold states characters, not variants, so a prediction that writes ``木d``
where the gold writes ``木`` has not misread the glyph.  ``Normalizer`` is used
with ``ignore_suffix=True`` for that reason; the strict number is printed beside
it so the two can never be confused.

Usage
-----
    python -m tools.ws2024 build --out data_ws2024
    python -m tools.ws2024 build --out data_ws2024 --font-version v1
    python -m tools.ws2024 eval --ckpt temp/gen/vitnest2_best.pt --n 0
    python -m tools.ws2024 eval --ckpt temp/gen/vibbox_best.pt --n 400
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_DEFAULT = Path(r"D:\github\ws2024-data\output")
FONTS_DEFAULT = Path(r"D:\github\ws2024-fonts\source")
DB_DEFAULT = Path(r"D:\github\ws2024\data\review\current-database.sqlite3")
API_DEFAULT = ROOT / "temp" / "zi" / "ws2024.json"

COVERAGE = 0.708  # glyph extent / frame measured on data_hi, see tools/gen_font_glyphs
RENDER = 1024  # rasterise large, then scale: keeps thin strokes crisp

# One font per submission set.  ``v1`` is the N26xx release the ws2024-data
# mapping table was cut from; ``latest`` is the N2932 (2026) release, whose
# glyphs are the reviewed shapes the zi.tools IDS describes.
FONTS_V1 = {
    "n2682-china-han": "n2682-g-20240727.ttf",
    "n2682-china-zhuang": "n2682-g-20240727.ttf",
    "n2683-rok": "n2683-rok-20240718.ttf",
    "n2684r-sat": "n2684r-sat-20240728.ttf",
    "n2685-tca": "n2685-tca-20240726.ttf",
    "n2686r-uk": "n2686-uk-20240728.ttf",
    "n2687-utc": "n2687-utc-20240626.ttf",
    "n2688r-v": "n2688r-v-20240727.ttf",
}
FONTS_LATEST = {
    "n2682-china-han": "n2932-g-20260429.ttf",
    "n2682-china-zhuang": "n2932-g-20260429.ttf",
    "n2683-rok": "n2932-rok-20260422.ttf",
    "n2684r-sat": "n2932-sat-20260417.ttf",
    "n2685-tca": "n2932-tca-20260407.ttf",
    "n2686r-uk": "n2932-uk-20260428.ttf",
    "n2687-utc": "n2932-utc-20260319.ttf",
    "n2688r-v": "n2932-v-20260319.ttf",
}
FONTS = {"v1": FONTS_V1, "latest": FONTS_LATEST}


def render_glyph(font_path: Path, char: str, size: int) -> Image.Image | None:
    """One glyph at the code-chart frame convention (``COVERAGE`` of the frame)."""
    font = ImageFont.truetype(str(font_path), size=RENDER)
    canvas = Image.new("L", (RENDER * 2, RENDER * 2), 255)
    ImageDraw.Draw(canvas).text((RENDER // 2, RENDER // 2), char, fill=0, font=font)
    box = Image.eval(canvas, lambda v: 255 - v).getbbox()
    if not box:
        return None
    sub = canvas.crop(box)
    inner = COVERAGE * size
    scale = inner / max(sub.size)
    sub = sub.resize((max(1, round(sub.width * scale)), max(1, round(sub.height * scale))), Image.LANCZOS)
    out = Image.new("L", (size, size), 255)
    out.paste(sub, ((size - sub.width) // 2, (size - sub.height) // 2))
    return out


def load_source(data_root: Path, db_path: Path) -> tuple[list[tuple[int, str, str]], dict[str, tuple[str, str]]]:
    """``(sn, reviewed_ids, source_reference)`` rows plus ``ref -> (set, code point)``.

    ``sn`` is the code-chart serial number and the zi.tools row order: row
    ``sn - 1`` of the JSON is this character's reviewed IDS.  The mapping table
    names each submission's font code point; all 4,674 rows have exactly one.
    """
    db = sqlite3.connect(str(db_path))
    rows = db.execute("select sn, ids, sources from characters order by sn").fetchall()
    db.close()
    mapping: dict[str, tuple[str, str]] = {}
    for path in sorted(data_root.glob("*-mapping.txt")):
        setname = path.name.replace("-mapping.txt", "")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ref, cp = line.split("\t")
                mapping[ref] = (setname, cp)
    return rows, mapping


def cmd_build(args: argparse.Namespace) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    api = [r[1] for r in json.loads(args.api.read_text(encoding="utf-8"))["rows"]]
    rows, mapping = load_source(args.data_root, args.db)
    if len(api) != len(rows):
        raise SystemExit(f"{len(api)} api rows vs {len(rows)} database characters")
    fonts = FONTS[args.font_version]
    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)

    labels, failed = [], []
    fallbacks = 0
    for sn, official, ref in rows:
        entry = mapping.get(ref)
        if entry is None:
            failed.append((sn, ref, "no code point"))
            continue
        setname, cp = entry
        char = chr(int(cp, 16))
        font_name = fonts[setname]
        img = render_glyph(args.fonts_root / font_name, char, args.size)
        if img is None:
            # Eight Korean submissions lost their private-use slot in the later
            # release; the v1 outline is the only drawing of them that exists.
            font_name = FONTS_V1[setname]
            img = render_glyph(args.fonts_root / font_name, char, args.size)
            fallbacks += 1
        if img is None:
            failed.append((sn, ref, "empty glyph"))
            continue
        name = f"{sn:05d}.png"
        img.save(out / "images" / name)
        labels.append({
            "file": f"images/{name}", "sn": sn, "ref": ref, "set": setname,
            "cp": cp, "font": font_name, "ids": api[sn - 1], "official_ids": official,
        })

    (out / "labels.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in labels) + "\n", encoding="utf-8")
    per_set = Counter(r["set"] for r in labels)
    print(f"{len(labels)} glyphs -> {out / 'labels.jsonl'}  ({args.size}px, fonts={args.font_version})")
    for k, v in sorted(per_set.items()):
        print(f"  {k:22s} {v:5d}")
    if fallbacks:
        print(f"v1 fallback for {fallbacks} submissions missing from the {args.font_version} release")
    if failed:
        print(f"not rendered: {len(failed)}")
        for f in failed[:10]:
            print("  ", f)


def cmd_eval(args: argparse.Namespace) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import torch

    from model.model import IDSOCRModel, model_kwargs_from_checkpoint, load_generator_state
    from model.tokenizer import IDSTokenizer
    from tools.eval_vs import predict, vocab_for
    from tools.grammar_decode import IdsGrammar
    from tools.structure import Normalizer, load_rules, load_label_rules, merge_rules, strip_context

    labels_dir = args.labels
    rows = [json.loads(line) for line in
            (labels_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if args.stride > 1:
        # Deterministic spread rather than a prefix: the rows are in code-chart
        # order, so a prefix is a radical slice and not a sample of the set.
        rows = rows[:: args.stride]
    if args.n:
        rows = rows[: args.n]
    def _load(p):
        with Image.open(p) as im:
            return im.convert("L").copy()
    images = [_load(labels_dir / r["file"]) for r in rows]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(vocab_for(ckpt))
    model = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                        pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    load_generator_state(model, ck["model_state_dict"])
    model.uses_bbox = bool(a.get("bbox", False))
    model.decoder.bbox_mode = a.get("bbox_mode", "embed")

    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    # Extra members whose per-step distributions are averaged with the primary
    # one; every checkpoint in this series shares the 380-token vocabulary.
    extras = []
    for spec in [s for s in (args.ensemble or "").split(",") if s]:
        p2 = Path(spec)
        ck2 = torch.load(p2, map_location=device, weights_only=False)
        a2 = ck2.get("args") or {}
        tok2 = IDSTokenizer.load_vocab(vocab_for(p2))
        if tok2.vocab_size != tok.vocab_size:
            raise SystemExit(f"{p2}: vocabulary {tok2.vocab_size} != {tok.vocab_size}")
        m2 = IDSOCRModel(vocab_size=tok2.vocab_size, bos_id=tok2.bos_id, eos_id=tok2.eos_id,
                         pad_id=tok2.pad_id, **model_kwargs_from_checkpoint(ck2)).to(device).eval()
        m2.load_state_dict(ck2["model_state_dict"])
        m2.uses_bbox = bool(a2.get("bbox", False))
        m2.decoder.bbox_mode = a2.get("bbox_mode", "embed")
        extras.append((m2, int(a2.get("mem_pool", 1) or 1)))

    size = args.image_size or a.get("image_size", 128)
    preds = predict(model, tok, gram, images, size, a.get("max_seq_len", 96),
                    args.beam, args.batch, device, int(a.get("mem_pool", 1) or 1),
                    len_alpha=args.len_alpha, scales=args.tta_scales,
                    dialect_filter=args.dialect_filter, dialect_mask=args.dialect_mask,
                    extras=extras, use_bbox=bool(a.get("bbox", False)),
                    gs_normalize=bool(a.get("enc_pplcnet", False)),
                    canonicalize=args.canonicalize,
                    smart=args.smart,
                    center=args.center,
                    augs=getattr(args, "tta_augs", None),
                    skip_base=getattr(args, "tta_no_base", False),
                    start_tokens=([tok._token_to_id[args.start_token]]
                                  if args.start_token else None))

    # Two rule tables, because the two dialects need a common level and there are
    # two defensible choices: lv0 is the level the training labels were resolved
    # from, lv1 is the repo's cross-system default (`tools/eval_vs.py`).  Variants
    # are ignored in both: the gold states characters, never a variant marker.
    #
    # The annotated training labels are merged in because the dictionary alone
    # rejects **14% of the model's own training targets** for their character
    # (`temp/ruler_selfcheck.py`): the pipeline's writing of a character and the
    # dictionary's writing differ, and only the pipeline's is what the model was
    # taught.  Merging them is worth +1.5 points on this set (0.7976 -> 0.8126).
    label_rules = load_label_rules(ROOT / "data_codecharts" / "labels.jsonl")
    tables = {
        "lv0": Normalizer(merge_rules(load_rules(ROOT / "ids" / "ids_lv0.txt"), label_rules),
                          ignore_suffix=True),
        "lv1": Normalizer(merge_rules(load_rules(ROOT / "ids" / "ids_lv1.txt"), label_rules),
                          ignore_suffix=True),
    }

    metrics = {k: {"top1": 0, "any": 0, "undecided": 0} for k in tables}
    strict = Normalizer(load_rules(ROOT / "ids" / "ids_lv1.txt"))
    exact = 0
    per_set = defaultdict(lambda: [0, 0])
    dump = []
    for r, cands in zip(rows, preds):
        pred = cands[0] if cands else ""
        gold_clean = strip_context(r["ids"])
        pred_clean = strip_context(pred)
        row = {"sn": r["sn"], "ref": r["ref"], "set": r["set"], "gold": r["ids"],
               "gold_clean": gold_clean,
               "pred": pred, "cands": cands, "exact": pred_clean == gold_clean}
        for level, norm in tables.items():
            verdict = norm.same(pred, r["ids"]) if pred else False
            # ``None`` means the expansion budget ran out: the row is not a miss,
            # it is undecided, and counting it as one hides a metric limit.
            hit = verdict is True
            metrics[level]["top1"] += hit
            metrics[level]["any"] += any(norm.same(c, r["ids"]) is True for c in cands if c)
            metrics[level]["undecided"] += verdict is None
            row[f"top1_{level}"] = hit
        row["strict"] = bool(pred_clean) and bool(strict.same(pred_clean, gold_clean))
        row["top1"] = row["top1_lv0"]
        exact += row["exact"]
        per_set[r["set"]][0] += row["top1"]
        per_set[r["set"]][1] += 1
        dump.append(row)
    n = len(rows)
    for level, m in metrics.items():
        decided = n - m["undecided"]
        print(f"{ckpt.stem}  ws2024  ruler={level}  n={n}  beam={args.beam}  "
              f"vs_ids(top1)={m['top1'] / n:.4f}  any@{args.beam}={m['any'] / n:.4f}  "
              f"decided={m['top1'] / decided:.4f} on {decided}  "
              f"undecided={m['undecided']}")
    print(f"  strict(variant-sensitive)={sum(r['strict'] for r in dump) / n:.4f}  "
          f"exact={exact / n:.4f}")
    for setname, (hit, total) in sorted(per_set.items()):
        print(f"  {setname:22s} {hit:5d}/{total:<5d} {hit / total:6.1%}")
    if args.out:
        Path(args.out).write_text(json.dumps({"metrics": metrics, "n": n, "rows": dump},
                                              ensure_ascii=False), encoding="utf-8")
        print(f"-> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="render glyphs and write labels.jsonl")
    b.add_argument("--out", type=Path, default=ROOT / "data_ws2024")
    b.add_argument("--size", type=int, default=384)
    b.add_argument("--font-version", choices=sorted(FONTS), default="latest")
    b.add_argument("--data-root", type=Path, default=DATA_DEFAULT)
    b.add_argument("--fonts-root", type=Path, default=FONTS_DEFAULT)
    b.add_argument("--db", type=Path, default=DB_DEFAULT)
    b.add_argument("--api", type=Path, default=API_DEFAULT)
    b.set_defaults(func=cmd_build)

    e = sub.add_parser("eval", help="score a checkpoint on the set")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--labels", type=Path, default=ROOT / "data_ws2024")
    e.add_argument("--n", type=int, default=0, help="0 = all rows")
    e.add_argument("--stride", type=int, default=1, help="keep every Nth row (deterministic spread)")
    e.add_argument("--beam", type=int, default=4)
    e.add_argument("--center", action="store_true",
                   help="crop to ink and centre without changing scale (fixes margins, avoids zoom)")
    e.add_argument("--smart", action="store_true",
                   help="raw resize for centred glyphs, canonicalize only for asymmetric margins")
    e.add_argument("--canonicalize", action="store_true",
                   help="crop to ink and centre at the training coverage before resize")
    e.add_argument("--image-size", type=int, default=0,
                   help="override the resize side (0 = checkpoint value); ViT pos-emb is dynamic")
    e.add_argument("--batch", type=int, default=6)
    e.add_argument("--dialect-filter", action="store_true")
    e.add_argument("--dialect-mask", action="store_true")
    e.add_argument("--len-alpha", type=float, default=0.0)
    e.add_argument("--tta-scales", nargs="*", type=float, default=None,
                   help="test-time views averaged per step, e.g. 1.0 1.15")
    e.add_argument("--tta-augs", nargs="*", default=None,
                   help="extra view perturbations averaged with the base views, "
                        "e.g. blur contrast rot2")
    e.add_argument("--tta-no-base", action="store_true",
                   help="drop the identity view and average only the --tta-augs views")
    e.add_argument("--ensemble", default="",
                   help="comma-separated extra checkpoints averaged with the primary one")
    e.add_argument("--start-token", default="",
                   help="forced first decoder token naming the output dialect (e.g. ①)")
    e.add_argument("--out", default="")
    e.set_defaults(func=cmd_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
