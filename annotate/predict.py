"""Run both readers over the N worklist and cache each one's top-5 IDS.

  ours : compactStruct_best.pt — character-level "compact" dialect, structure-aware
         (WS2024 full-set vs_char 0.9341, the best single checkpoint of ours).
  GS   : GlyphStudio IDS branch, the two checkpoints its own inference_config.json
         pairs (model.pt + ensemble_1.pt), character-level recursive dialect.

Output: annotate/data/predictions.json
    { generated_at, models, items: { ziid: {ours:[...5], gs:[...5], agree: bool} } }

Usage:
    .venv\\Scripts\\python.exe annotate\\predict.py
    .venv\\Scripts\\python.exe annotate\\predict.py --limit 10 --no-gs
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
GS = REPO / "temp" / "gs"
sys.path.insert(0, str(GS / "glyphstudio" / "vendor"))

OURS_DEFAULT = "temp/gen/compactStruct_best.pt"


def dedupe(cands: list[str], n: int = 5) -> list[str]:
    out: list[str] = []
    for c in cands:
        c = (c or "").strip()
        if c and c not in out:
            out.append(c)
        if len(out) >= n:
            break
    return out


def run_ours(ckpt_path: Path, images: list[Image.Image], device, beam: int, batch: int):
    from model.model import IDSOCRModel, model_kwargs_from_checkpoint, load_generator_state
    from model.tokenizer import IDSTokenizer
    from tools.eval_vs import predict, vocab_for
    from tools.grammar_decode import IdsGrammar

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(vocab_for(ckpt_path))
    model = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                        pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    load_generator_state(model, ck["model_state_dict"])
    model.uses_bbox = bool(a.get("bbox", False))
    model.decoder.bbox_mode = a.get("bbox_mode", "embed")
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    preds = predict(model, tok, gram, images, a.get("image_size", 128), a.get("max_seq_len", 96),
                    beam, batch, device, int(a.get("mem_pool", 1) or 1),
                    use_bbox=bool(a.get("bbox", False)))
    del model
    torch.cuda.empty_cache()
    return [dedupe(p) for p in preds]


def run_gs(ids_dir: Path, images: list[Image.Image], device, beam: int, batch: int, ensemble: bool):
    from ids_model import IDSModel
    from canonical_output import CanonicalOutput
    from beam_batch import beam_batch
    from render_utils import normalize_image

    names = ["model.pt", "ensemble_1.pt"] if ensemble else ["model.pt"]
    models = []
    for fn in names:
        ck = torch.load(ids_dir / fn, map_location="cpu", weights_only=True)
        m = IDSModel(ck["vocab"], ck["args"]["dim"], ck["args"]["layers"],
                     tree_position=ck["args"].get("tree_position", False))
        m.load_state_dict(ck["model"])
        models.append(m.eval().to(device))
    policy = CanonicalOutput(json.loads((ids_dir / "component_output_policy.json").read_text(encoding="utf-8")))

    out: list[list[str]] = []
    for s in range(0, len(images), batch):
        chunk = images[s:s + batch]
        tensors = []
        for im in chunk:
            x = np.asarray(normalize_image(im.convert("L")), dtype=np.float32) / 127.5 - 1.0
            tensors.append(torch.from_numpy(np.repeat(x[None], 3, axis=0)))
        tensor = torch.stack(tensors).to(device)
        with torch.inference_mode():
            beams = beam_batch(models, tensor, beam)
        for raw in beams:
            cands = policy.apply(raw, merge=True)
            out.append(dedupe([c["ids"] for c in cands]))
    del models
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO / "annotate" / "data"))
    ap.add_argument("--ours-ckpt", default=OURS_DEFAULT)
    ap.add_argument("--gs-ensemble", action="store_true", default=True)
    ap.add_argument("--gs-single", dest="gs_ensemble", action="store_false")
    ap.add_argument("--beam-ours", type=int, default=8)
    ap.add_argument("--beam-gs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all items")
    ap.add_argument("--no-ours", action="store_true")
    ap.add_argument("--no-gs", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = Path(args.data)
    out_path = Path(args.out) if args.out else data / "predictions.json"
    items = json.loads((data / "items.json").read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]
    # 一次读进内存（8k 条时别同时开几千个文件句柄）
    images = []
    for it in items:
        with Image.open(data / it["glyph"]) as im:
            im.load()
            images.append(im.copy())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"items {len(items)}  device {device}", flush=True)

    ours: dict[str, list[str]] = {}
    gs: dict[str, list[str]] = {}

    if not args.no_ours:
        ckpt = Path(args.ours_ckpt)
        if not ckpt.is_absolute():
            ckpt = REPO / ckpt
        t0 = time.time()
        preds = run_ours(ckpt, images, device, args.beam_ours, args.batch)
        ours = {it["ziid"]: p for it, p in zip(items, preds)}
        print(f"ours: {len(preds)} in {time.time() - t0:.0f}s", flush=True)

    if not args.no_gs:
        t0 = time.time()
        preds = run_gs(GS / "models" / "ids", images, device, args.beam_gs, args.batch, args.gs_ensemble)
        gs = {it["ziid"]: p for it, p in zip(items, preds)}
        print(f"gs:   {len(preds)} in {time.time() - t0:.0f}s", flush=True)

    rows: dict[str, dict] = {}
    agree = 0
    for it in items:
        z = it["ziid"]
        o, g = ours.get(z, []), gs.get(z, [])
        same = bool(o and g and o[0] == g[0])
        agree += same
        rows[z] = {"ours": o, "gs": g, "agree": same}

    meta = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "models": {
            "ours": {"checkpoint": str(Path(args.ours_ckpt)), "beam": args.beam_ours,
                     "name": "咱的模型 · compactStruct"},
            "gs": {"ids_dir": str(GS / "models" / "ids"), "beam": args.beam_gs,
                   "ensemble": args.gs_ensemble,
                   "name": "GlyphStudio · IDS" + (" ensemble" if args.gs_ensemble else "")},
        },
        "items": rows,
    }
    out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"top-1 agreement: {agree}/{len(items)}")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
