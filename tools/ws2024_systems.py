"""Every system, one sample, one ruler: IRG WS2024.

Runs this repo's checkpoints, GlyphStudio's IDS branch (single and two-model
ensemble) and Unicode head, and han2ids v0.5 on the same WS2024 rows, then scores
all of them with the set's ruler (`Normalizer(ignore_suffix=True)`).

The point of the table is that the dialects differ:
  * ours: enhanced IDS, leaves may be stroke programs;
  * GlyphStudio IDS: lv1 character decomposition, no stroke programs;
  * GlyphStudio Unicode: a single character, which for a WS2024 submission has
    no code point -- the head can only answer with a lookalike;
  * han2ids: its own IDS dialect.

Usage:
    python -m tools.ws2024_systems --stride 5
    python -m tools.ws2024_systems --stride 5 --systems ours gs_ids
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

REPO = Path(r"D:\Github\ocr")
GS = REPO / "temp" / "gs"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(GS / "glyphstudio" / "vendor"))
sys.path.insert(0, str(REPO / "temp" / "h2i_src"))

from tools.structure import Normalizer, load_rules  # noqa: E402

LABELS = REPO / "data_ws2024" / "labels.jsonl"

OURS = [
    ("ours vitnest2", "temp/gen/vitnest2_best.pt"),
    ("ours vitmrg3", "temp/gen/vitmrg3_best.pt"),
    ("ours vibbox", "temp/gen/vibbox_best.pt"),
    ("ours vibbias", "temp/gen/vibbias_best.pt"),
]


def load_rows(stride: int, n: int) -> list[dict]:
    rows = [json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines() if line]
    if stride > 1:
        rows = rows[::stride]
    return rows[:n] if n else rows


def score(preds: list[list[str]], rows: list[dict], norms: dict[str, Normalizer]) -> dict:
    out = {}
    for name, norm in norms.items():
        top1 = anyk = undec = prim = 0
        for cands, r in zip(preds, rows):
            p = cands[0] if cands else ""
            v = norm.same(p, r["ids"]) if p else False
            undec += v is None
            top1 += v is True
            anyk += any(norm.same(c, r["ids"]) is True for c in cands if c)
            prim += "#(" in p
        n = len(rows)
        out[name] = {"n": n, "top1": top1 / n, "any": anyk / n,
                     "undecided": undec / n, "primitive_output": prim / n}
    return out


# ---------------------------------------------------------------- ours
def run_ours(ckpt: str, images: list[Image.Image], device) -> list[list[str]]:
    from model.model import IDSOCRModel, model_kwargs_from_checkpoint, load_generator_state
    from model.tokenizer import IDSTokenizer
    from tools.eval_vs import predict, vocab_for
    from tools.grammar_decode import IdsGrammar

    path = REPO / ckpt
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(vocab_for(path))
    model = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                        pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    load_generator_state(model, ck["model_state_dict"])
    model.uses_bbox = bool(a.get("bbox", False))
    model.decoder.bbox_mode = a.get("bbox_mode", "embed")
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    out = predict(model, tok, gram, images, a.get("image_size", 128), a.get("max_seq_len", 96),
                  args.beam, args.batch, device, int(a.get("mem_pool", 1) or 1),
                  use_bbox=bool(a.get("bbox", False)))
    del model
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- GlyphStudio
def gs_models(names: list[str], device):
    from ids_model import IDSModel

    models = []
    for name in names:
        ck = torch.load(GS / "models" / "ids" / name, map_location="cpu", weights_only=True)
        m = IDSModel(ck["vocab"], ck["args"]["dim"], ck["args"]["layers"],
                     tree_position=ck["args"].get("tree_position", False))
        m.load_state_dict(ck["model"])
        m.eval()
        models.append(m.to(device))
    ids_dir = GS / "models" / "ids"
    from canonical_output import CanonicalOutput

    policy = CanonicalOutput(json.loads((ids_dir / "component_output_policy.json").read_text(encoding="utf-8")))
    return models, policy


def run_gs(names: list[str], images: list[Image.Image], device, beam: int) -> list[list[str]]:
    from beam_batch import beam_batch
    from render_utils import normalize_image

    models, policy = gs_models(names, device)
    out = []
    t0 = time.time()
    for s in range(0, len(images), args.batch):
        chunk = images[s:s + args.batch]
        tensors = []
        for im in chunk:
            a = np.asarray(normalize_image(im.convert("L")), dtype=np.float32) / 127.5 - 1.0
            tensors.append(torch.from_numpy(np.repeat(a[None], 3, axis=0)))
        batch = torch.stack(tensors).to(device)
        with torch.inference_mode():
            beams = beam_batch(models, batch, beam)
            for raw in beams:
                cands = policy.apply(raw, merge=True)
                out.append([c["ids"] for c in cands][:5])
        if s % (args.batch * 20) == 0:
            print(f"    gs {len(out)}/{len(images)} ({time.time() - t0:.0f}s)", flush=True)
    del models
    torch.cuda.empty_cache()
    return out


def run_gs_unicode(images: list[Image.Image]) -> list[list[str]]:
    import cv2
    import onnxruntime as ort
    from render_utils import normalize_image

    meta = json.loads((GS / "models" / "unicode" / "metadata.json").read_text(encoding="utf-8"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(GS / "models" / "unicode" / "model.onnx"),
                                sess_options=opts, providers=["CPUExecutionProvider"])
    vocab, (c, h, w) = meta["vocab"], meta["image_shape"]
    inp = sess.get_inputs()[0].name
    out = []
    for s in range(0, len(images), 32):
        chunk = images[s:s + 32]
        batch = []
        for im in chunk:
            rgb = normalize_image(im.convert("RGBA")).convert("RGB")
            iw = min(math.ceil(h * rgb.width / rgb.height), w)
            a = cv2.resize(np.asarray(rgb)[:, :, ::-1], (iw, h), interpolation=cv2.INTER_LINEAR)
            a = a.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1
            z = np.zeros((c, h, w), np.float32)
            z[:, :, :iw] = a
            batch.append(z)
        frames_all = sess.run(None, {inp: np.stack(batch)})[0]
        for frames in frames_all:
            if not np.allclose(frames.sum(-1), 1, rtol=.002, atol=.002):
                e = np.exp(frames - frames.max(-1, keepdims=True))
                frames = e / e.sum(-1, keepdims=True)
            idx, sc = frames.argmax(-1), frames.max(-1)
            last, text = None, []
            for i, _ in zip(idx, sc):
                if i != last and i != 0:
                    text.append(vocab[i])
                last = i
            out.append(["".join(text)])
    return out


# ---------------------------------------------------------------- han2ids
def run_han2ids(images: list[Image.Image], device) -> list[list[str]]:
    from han2ids.grammar import generate
    from han2ids.model import GlyphIDS
    from han2ids.tokenizer import Vocabulary

    ck = torch.load(REPO / "temp/h2i_ckpt/han2ids-v0.5.pt", map_location="cpu", weights_only=False)
    itos = ck["itos"]
    model = GlyphIDS(len(itos), ck["args"]["encoder"], max_len=ck["args"].get("max_len", 48))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    vocab = Vocabulary(itos)

    def prepare(image: Image.Image):
        if image.mode in ("LA", "RGBA", "PA"):
            ground = Image.new("RGBA", image.size, (255, 255, 255, 255))
            ground.alpha_composite(image.convert("RGBA"))
            image = ground.convert("L")
        else:
            image = image.convert("L")
        array = np.asarray(image)
        if array.mean() < 127:
            image = ImageOps.invert(image)
        padded = ImageOps.pad(image, (224, 224), color=255)
        x = torch.from_numpy(np.asarray(padded, dtype=np.float32) / 255)
        return x.unsqueeze(0).repeat(3, 1, 1).sub_(0.5).div_(0.5)

    out = []
    for s in range(0, len(images), args.batch):
        chunk = images[s:s + args.batch]
        xb = torch.stack([prepare(im) for im in chunk]).to(device)
        tokens, _ = generate(model, xb, itos)
        out.extend([[vocab.decode(t)] for t in tokens.tolist()])
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    global args
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--gs-beam", type=int, default=5)
    ap.add_argument("--systems", nargs="+",
                    default=["ours", "gs_ids", "gs_ens", "gs_uni", "h2i"])
    ap.add_argument("--out", default="temp/gen/ws2024_compare.json")
    args = ap.parse_args()

    rows = load_rows(args.stride, args.n)
    images = [Image.open(REPO / "data_ws2024" / r["file"]) for r in rows]
    # Two rule tables, because the model's training labels were built on lv0 and
    # the repo's cross-system ruler defaults to lv1.  Both are printed so the
    # reader sees how much of a gap is convention rather than reading.
    norms = {"lv0": Normalizer(load_rules(REPO / "ids" / "ids_lv0.txt"), ignore_suffix=True),
             "lv1": Normalizer(load_rules(REPO / "ids" / "ids_lv1.txt"), ignore_suffix=True)}
    print(f"rows {len(rows)}  stride {args.stride}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results: dict[str, dict] = {}
    store: dict[str, list] = {}

    def record(tag: str, preds: list[list[str]], t0: float) -> None:
        results[tag] = score(preds, rows, norms)
        store[tag] = [p[0] if p else "" for p in preds]
        m0, m1 = results[tag]["lv0"], results[tag]["lv1"]
        print(f"{tag:16s} n={m0['n']}  lv0={m0['top1']:.4f}/{m0['any']:.4f}  "
              f"lv1={m1['top1']:.4f}/{m1['any']:.4f}  und={m0['undecided']:.3f}  "
              f"prim={m0['primitive_output']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    if "ours" in args.systems:
        for tag, ckpt in OURS:
            t0 = time.time()
            record(tag, run_ours(ckpt, images, device), t0)

    for tag, names, key in (("gs ids", ["model.pt"], "gs_ids"),
                            ("gs ens", ["model.pt", "ensemble_1.pt"], "gs_ens")):
        if key in args.systems:
            t0 = time.time()
            record(tag, run_gs(names, images, device, args.gs_beam), t0)

    if "gs_uni" in args.systems:
        t0 = time.time()
        record("gs unicode", run_gs_unicode(images), t0)

    if "h2i" in args.systems:
        t0 = time.time()
        record("han2ids", run_han2ids(images, device), t0)

    print("\n| system | n | lv0 top1 | lv1 top1 | any (lv0) | undecided | writes #(...) |")
    print("|---|---|---|---|---|---|---|")
    for tag, m in results.items():
        print(f"| {tag} | {m['lv0']['n']} | {m['lv0']['top1']:.4f} | {m['lv1']['top1']:.4f} | "
              f"{m['lv0']['any']:.4f} | {m['lv0']['undecided']:.3f} | {m['lv0']['primitive_output']:.3f} |")

    Path(args.out).write_text(json.dumps(
        {"stride": args.stride, "n": len(rows), "metrics": results,
         "preds": store, "sn": [r["sn"] for r in rows],
         "gold": [r["ids"] for r in rows]}, ensure_ascii=False), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
