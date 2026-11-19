"""Can a closed-set reader describe a glyph that is not a character?

Every cross-system number so far is measured on characters that exist, so a system
whose vocabulary contains them can answer by recognition.  The synthetic
compositions (`tools/gen_compose.py`) are the one input where that route is closed:
they are not characters, they are in no dictionary, and their parts are real glyphs
from real fonts at the codechart frame convention.  A reader that actually segments
and names parts can describe them; a reader that answers "which character is this"
has no right answer to give.

This probe runs both readers on the same composition images and scores the
descriptions against the composition's own label with the dictionary-only normal
form (`tools/structure.py`), which is the rule table that applies to strings that are
not characters.

    python -m tools.open_vocab_probe --n 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.structure import Normalizer, load_rules  # noqa: E402


def load_compositions(n: int, seed: int = 0):
    rows = []
    for d in ("data_compose", "data_compose2", "data_compose3"):
        p = ROOT / d / "labels.jsonl"
        if not p.exists():
            continue
        rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l]
    import random

    random.Random(seed).shuffle(rows)
    return rows[:n]


@torch.inference_mode()
def run_gs(images: list[Image.Image], beam: int = 5):
    gs = ROOT / "temp" / "gs"
    sys.path.insert(0, str(gs / "glyphstudio" / "vendor"))
    from beam_batch import beam_batch
    from canonical_output import CanonicalOutput
    from ids_model import IDSModel
    from render_utils import normalize_image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids_dir = gs / "models" / "ids"
    models = []
    for name in ("model.pt", "ensemble_1.pt"):
        ck = torch.load(ids_dir / name, map_location="cpu", weights_only=True)
        m = IDSModel(ck["vocab"], ck["args"]["dim"], ck["args"]["layers"],
                     tree_position=ck["args"].get("tree_position", False))
        m.load_state_dict(ck["model"])
        models.append(m.to(device).eval())
    policy = CanonicalOutput(json.loads((ids_dir / "component_output_policy.json").read_text(encoding="utf-8")))

    out = []
    for i in range(0, len(images), 8):
        chunk = images[i : i + 8]
        xb = torch.stack([
            torch.from_numpy(np.repeat(
                np.asarray(normalize_image(im.convert("L")), dtype=np.float32)[None] / 127.5 - 1.0, 3, axis=0))
            for im in chunk
        ]).to(device)
        beams = beam_batch(models, xb, beam)
        for raw in beams:
            cands = policy.apply(raw, merge=True)
            out.append(cands[0]["ids"] if cands else "")
    return out


@torch.inference_mode()
def run_ours(images: list[Image.Image], ckpt: str, vocab: str, beam: int = 4, batch: int = 6):
    from model.model import IDSOCRModel, model_kwargs_from_checkpoint, load_generator_state
    from model.tokenizer import IDSTokenizer
    from tools.grammar_decode import IdsGrammar, constrained_beam

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ROOT / ckpt, map_location=device, weights_only=False)
    tok = IDSTokenizer.load_vocab(ROOT / vocab)
    model = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                        pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    load_generator_state(model, ck["model_state_dict"])
    size = (ck.get("args") or {}).get("image_size", 192)
    max_len = (ck.get("args") or {}).get("max_seq_len", 96)
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    out = []
    for i in range(0, len(images), batch):
        xb = torch.stack([
            torch.from_numpy(np.asarray(im.convert("L").resize((size, size), Image.BILINEAR),
                                        dtype=np.float32) / 127.5 - 1.0)[None]
            for im in images[i : i + batch]
        ]).to(device)
        seqs = constrained_beam(model, xb, tok._id_to_token, tok.bos_id, tok.eos_id, beam=beam,
                               max_len=max_len, grammar=gram, return_n=1, memory=model.encoder(xb))
        for e in seqs:
            if e and isinstance(e[0], int):
                e = [e]
            out.append(tok.decode(e[0], strip_special=True) if e else "")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--ckpt", default="temp/gen/comp2_best.pt")
    ap.add_argument("--vocab", default="temp/gen/s1_vocab.txt")
    ap.add_argument("--out", default="temp/gen/open_vocab_probe.json")
    args = ap.parse_args()

    rows = load_compositions(args.n)
    dirs = {"data_compose": "data_compose", "data_compose2": "data_compose2", "data_compose3": "data_compose3"}
    images = []
    for r in rows:
        root = r["file"].split("/")[1]  # images/<tag>/<n>.png
        base = {"compose": "data_compose", "compose2": "data_compose2", "compose3": "data_compose3"}[root]
        images.append(Image.open(ROOT / base / r["file"]).convert("L"))
    print(f"composition probe: {len(rows)} images", flush=True)

    norm = Normalizer(load_rules())
    results = {}
    gs = run_gs(images)
    ours = run_ours(images, args.ckpt, args.vocab)
    for name, preds in (("glyphstudio", gs), ("ours", ours)):
        ok = sum(bool(p) and bool(norm.same(p, r["ids"])) for p, r in zip(preds, rows))
        chars = sum(1 for p in preds if p and any(c.isdigit() is False and ord(c) > 0x2E80 for c in p))
        results[name] = {"vs_ids": ok / len(rows), "n": len(rows),
                         "mean_len": sum(len(p) for p in preds) / len(preds)}
        print(f"{name:12s} vs_ids={ok / len(rows):.4f}  mean output length={results[name]['mean_len']:.1f}")

    print("\nexamples (label -> prediction):")
    for r, g, o in list(zip(rows, gs, ours))[:6]:
        print(f"  gold {r['ids'][:48]}")
        print(f"  gs   {g[:48] if g else '<empty>'}")
        print(f"  ours {o[:48]}")
    Path(ROOT / args.out).write_text(json.dumps(
        [{"gold": r["ids"], "gs": g, "ours": o} for r, g, o in zip(rows, gs, ours)],
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
