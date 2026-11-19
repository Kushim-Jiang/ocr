"""Measure latency and throughput, because nobody else publishes it.

GlyphStudio's benchmark explicitly records no timings; han2ids reports none. So
"which system is faster" has been an assumption. This measures the wall clock of
a complete read -- preprocessing, encoder, and the full grammar-constrained
search -- for every reader on the same machine and the same images.

Two configurations are reported because they answer different questions:

``batch 1``  a person uploading one glyph; latency is what they feel.
``batch 8``  a corpus run; throughput is what a job costs.

The encoder is timed apart from the search, because a 192 px model keeps 2,304
memory tokens while a 128 px PPLCNet keeps a few dozen, so the ratio between the
two phases is not the ratio between the two model sizes.

Usage::

    python -m tools.bench_inference --systems ours,gs2,han2ids --repeat 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(fn, repeat: int) -> tuple[float, float]:
    """``(median_ms, min_ms)`` over *repeat* runs, after one warmup call."""
    fn()
    _sync()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        _sync()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times), min(times)


def _load_images(paths: list[Path]) -> list[Image.Image]:
    return [Image.open(p).convert("L") for p in paths]


def _paths(root: Path, labels: str, n: int) -> list[Path]:
    rows = [json.loads(line) for line in
            (root / labels).read_text(encoding="utf-8").splitlines() if line]
    return [root / "images" / row["file"] for row in rows[:n]]


def bench_ours(paths: list[Path], ckpt: Path, vocab: Path, beams: list[int], batch: int,
               repeat: int, pool_k: int = 1) -> list[dict]:
    from model.model import IDSOCRModel, model_kwargs_from_checkpoint, load_generator_state
    from model.tokenizer import IDSTokenizer
    from tools.grammar_decode import IdsGrammar, constrained_beam

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    tok = IDSTokenizer.load_vocab(vocab)
    model = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                        pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    load_generator_state(model, ck["model_state_dict"])
    args = ck.get("args") or {}
    size, max_len = args.get("image_size", 128), args.get("max_seq_len", 96)
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)

    def compress(mem: torch.Tensor) -> torch.Tensor:
        """Average-pool the memory 2-D, the same way `--mem-pool` does elsewhere."""
        if pool_k < 2:
            return mem
        side = int(round(mem.shape[1] ** 0.5))
        x = mem.transpose(1, 2).reshape(mem.shape[0], mem.shape[2], side, side)
        return torch.nn.functional.avg_pool2d(x, pool_k).flatten(2).transpose(1, 2)

    def preprocess(group: list[Path]) -> torch.Tensor:
        return torch.stack([torch.from_numpy(np.asarray(
            Image.open(p).convert("L").resize((size, size), Image.BILINEAR),
            dtype=np.float32) / 127.5 - 1)[None] for p in group]).to(device)

    rows = []
    tokens = (size // args.get("patch_size", 4)) ** 2
    for beam in beams:
        for b in (1, batch):
            group = paths[:b]
            xb = preprocess(group)

            def enc():
                model.encoder(xb)

            enc_ms, _ = _timed(enc, repeat)

            def read():
                with torch.no_grad():
                    mem = compress(model.encoder(xb))
                constrained_beam(model, xb, tok._id_to_token, tok.bos_id, tok.eos_id,
                                 beam=beam, max_len=max_len, grammar=gram, return_n=1,
                                 memory=mem)

            ms, _ = _timed(read, repeat)
            rows.append({"system": f"ours/beam{beam}/pool{pool_k}", "batch": b,
                         "ms_per_image": ms / b, "total_ms": ms,
                         "encoder_ms_per_image": enc_ms / b,
                         "tokens": tokens // (pool_k * pool_k)})
    return rows


def bench_glyphstudio(paths: list[Path], names: list[str], beams: list[int], batch: int,
                      repeat: int) -> list[dict]:
    gs = ROOT / "temp" / "gs"
    sys.path.insert(0, str(gs / "glyphstudio" / "vendor"))
    from beam_batch import beam_batch
    from ids_model import IDSModel
    from render_utils import normalize_image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for name in names:
        ck = torch.load(gs / "models" / "ids" / name, map_location="cpu", weights_only=True)
        m = IDSModel(ck["vocab"], ck["args"]["dim"], ck["args"]["layers"],
                     tree_position=ck["args"].get("tree_position", False))
        m.load_state_dict(ck["model"])
        models.append(m.to(device).eval())

    def preprocess(group: list[Path]) -> torch.Tensor:
        return torch.stack([torch.from_numpy(np.repeat(
            np.asarray(normalize_image(Image.open(p).convert("RGBA")), dtype=np.float32)[None]
            / 127.5 - 1.0, 3, axis=0)) for p in group]).to(device)

    rows = []
    for beam in beams:
        for b in (1, batch):
            group = paths[:b]
            xb = preprocess(group)

            def enc():
                for m in models:
                    m.encode(xb)

            enc_ms, _ = _timed(enc, repeat)

            def read():
                with torch.inference_mode():
                    beam_batch(models, xb, beam)

            ms, _ = _timed(read, repeat)
            rows.append({"system": f"gs/{len(models)}model-beam{beam}", "batch": b,
                         "ms_per_image": ms / b, "total_ms": ms,
                         "encoder_ms_per_image": enc_ms / b, "tokens": 16})
    return rows


def bench_han2ids(paths: list[Path], ckpt: Path, batch: int, repeat: int) -> list[dict]:
    sys.path.insert(0, str(ROOT / "temp" / "h2i_src"))
    from han2ids.grammar import generate
    from han2ids.model import GlyphIDS
    from han2ids.tokenizer import Vocabulary

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    itos = payload["itos"]
    model = GlyphIDS(len(itos), payload["args"]["encoder"],
                     max_len=payload["args"].get("max_len", 48))
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    Vocabulary(itos)

    def prepare(image: Image.Image) -> torch.Tensor:
        from PIL import ImageOps
        image = image.convert("L")
        if np.asarray(image).mean() < 127:
            image = ImageOps.invert(image)
        padded = ImageOps.pad(image, (224, 224), color=255)
        x = torch.from_numpy(np.asarray(padded, dtype=np.float32) / 255)
        return x.unsqueeze(0).repeat(3, 1, 1).sub_(0.5).div_(0.5)

    rows = []
    for b in (1, batch):
        group = paths[:b]
        xb = torch.stack([prepare(Image.open(p)) for p in group]).to(device)

        def enc():
            model.encoder(xb)

        enc_ms, _ = _timed(enc, repeat)

        def read():
            generate(model, xb, itos)

        ms, _ = _timed(read, repeat)
        rows.append({"system": "han2ids/greedy", "batch": b, "ms_per_image": ms / b,
                     "total_ms": ms, "encoder_ms_per_image": enc_ms / b, "tokens": 196})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--systems", default="ours,gs2,han2ids")
    ap.add_argument("--n", type=int, default=8, help="images to use (>= largest batch)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--beams", nargs="*", type=int, default=[1, 4])
    ap.add_argument("--gs-beams", nargs="*", type=int, default=[5])
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--ours", default="temp/gen/res192_best.pt")
    ap.add_argument("--vocab", default="temp/gen/s1_vocab.txt")
    ap.add_argument("--mem-pool", type=int, default=1,
                    help="average-pool the encoder memory by this factor before decoding; "
                         "2 is about 2x faster at equal accuracy on Ext J (see docs)")
    ap.add_argument("--gs-models", nargs="*", default=["model.pt", "ensemble_1.pt"])
    ap.add_argument("--h2i", default="temp/h2i_ckpt/han2ids-v0.5.pt")
    ap.add_argument("--root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_extj.jsonl")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.6)
        print(f"device cuda  {torch.cuda.get_device_name(0)}")
    else:
        print("device cpu")

    paths = _paths(ROOT / args.root, args.labels, args.n)
    print(f"images {len(paths)}  batch {args.batch}  repeat {args.repeat}\n")
    rows: list[dict] = []
    for name in [s.strip() for s in args.systems.split(",") if s.strip()]:
        t0 = time.perf_counter()
        if name == "ours":
            rows += bench_ours(paths, ROOT / args.ours, ROOT / args.vocab, args.beams,
                               args.batch, args.repeat, args.mem_pool)
        elif name == "gs1":
            rows += bench_glyphstudio(paths, args.gs_models[:1], args.gs_beams, args.batch, args.repeat)
        elif name == "gs2":
            rows += bench_glyphstudio(paths, args.gs_models, args.gs_beams, args.batch, args.repeat)
        elif name == "han2ids":
            rows += bench_han2ids(paths, ROOT / args.h2i, args.batch, args.repeat)
        else:
            raise SystemExit(f"unknown system {name!r}")
        print(f"  {name} done in {time.perf_counter() - t0:.0f}s", flush=True)

    print(f"\n{'system':22s}{'batch':>6s}{'ms/image':>10s}{'img/s':>8s}{'enc ms/img':>11s}{'tokens':>7s}")
    for r in rows:
        print(f"{r['system']:22s}{r['batch']:6d}{r['ms_per_image']:10.1f}"
              f"{1000.0 / r['ms_per_image']:8.1f}{r['encoder_ms_per_image']:11.1f}{r['tokens']:7d}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"\n-> {args.json}")


if __name__ == "__main__":
    main()
