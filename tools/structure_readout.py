"""Does the model read the arrangement, or does it recall the character?

Ext J accuracy cannot tell the two apart: every holdout answer is a character
whose parts the model has seen in many contexts, so a model that recognises the
*multiset* of parts and emits that character's usual decomposition scores well
without ever looking at where the parts are.

This tool removes the identity and keeps the pixels.  For every holdout glyph
whose root operator is ``⿰``/``⿱`` it exchanges the two halves of the stored
canvas -- the gutter sits on the midline of the code-chart layout, so the halves
swap without touching scale, weight or margins -- and asks for a description.
Only one answer is correct: the exchanged IDS.  That answer names no character.

Three numbers per checkpoint:

``orig``   accuracy on the unmodified images (the usual number)
``swap``   accuracy on the exchanged twins; reachable only by reading position
``keeps``  it reproduced the *original* structure despite the exchange, i.e. the
           edit did not reach the answer at all

Measured on 200 pairs (2026-11-13): ``res192_best`` (``--enc-pos`` off) scores
orig 0.710 / swap 0.000 / keeps 0.715, and ``pos1_best`` (``--enc-pos`` on)
scores 0.675 / 0.075 / 0.000.  The arrangement changes 71.5% of the answers in
one case and none in the other, which is the opposite of what the Ext J table
implied -- see docs/2026-11-13-glyphstudio-comparison.md.

Usage::

    python -m tools.structure_readout --ckpt temp/gen/res192_best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import IDSComposite, parse_node_with_pos  # noqa: E402
from model.model import (  # noqa: E402
    IDSOCRModel,
    load_generator_state,
    model_kwargs_from_checkpoint,
)
from model.tokenizer import IDSTokenizer  # noqa: E402
from tools.grammar_decode import IdsGrammar, constrained_beam  # noqa: E402
from tools.target_set import same_glyph  # noqa: E402

EXCHANGE_OPS = ("⿰", "⿱")


def split_two(ids: str) -> tuple[str, str, str] | None:
    """``(operator, first_child, second_child)`` for a binary root, else ``None``."""
    try:
        node, _ = parse_node_with_pos(ids)
        if not isinstance(node, IDSComposite) or node.operator not in EXCHANGE_OPS:
            return None
        if len(node.children) != 2:
            return None
        head = len(node.operator) + (len(node.bracket_param) + 2 if node.bracket_param else 0)
        _, used = parse_node_with_pos(ids[head:])
        first, second = ids[head:head + used], ids[head + used:]
        return (node.operator, first, second) if first and second else None
    except Exception:  # noqa: BLE001 - an unparseable label is simply not usable
        return None


def exchange_halves(im: Image.Image, op: str) -> Image.Image:
    """Swap the two blocks across the canvas midline."""
    w, h = im.size
    out = Image.new(im.mode, im.size)
    if op == "⿰":
        x = w // 2
        left, right = im.crop((0, 0, x, h)), im.crop((x, 0, w, h))
        out.paste(right, (0, 0))
        out.paste(left, (w - left.width, 0))
        return out
    y = h // 2
    top, bottom = im.crop((0, 0, w, y)), im.crop((0, y, w, h))
    out.paste(bottom, (0, 0))
    out.paste(top, (0, h - top.height))
    return out


def pairs(rows: list[dict], root: Path, limit: int) -> list[dict]:
    out = []
    for row in rows:
        parts = split_two(row["ids"])
        if parts is None:
            continue
        op, a, b = parts
        im = Image.open(root / "images" / row["file"]).convert("L")
        out.append({"char": row["composed"], "op": op, "gold": row["ids"], "gold_swap": op + b + a,
                    "orig": im, "swap": exchange_halves(im, op)})
        if len(out) >= limit:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="temp/gen/res192_best.pt")
    ap.add_argument("--vocab", default="")
    ap.add_argument("--labels", default="labels_extj.jsonl")
    ap.add_argument("--root", default="data_codecharts")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path(args.root)
    rows = [json.loads(ln) for ln in (root / args.labels).read_text(encoding="utf-8").splitlines() if ln]
    data = pairs(rows, root, args.n)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    ca = ck.get("args") or {}
    vocab = Path(args.vocab) if args.vocab else Path(args.ckpt).parent / "s1_vocab.txt"
    tok = IDSTokenizer.load_vocab(vocab)
    model = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                        pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device)
    load_generator_state(model, ck["model_state_dict"])
    model.eval()
    size, max_len = ca.get("image_size", 128), ca.get("max_seq_len", 96)
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    print(f"{Path(args.ckpt).name}  enc_pos={ca.get('enc_pos')}  size={size}  pairs={len(data)}", flush=True)

    def encode(images: list[Image.Image]) -> list[str]:
        out = []
        for s in range(0, len(images), args.batch_size):
            chunk = images[s:s + args.batch_size]
            xb = torch.stack([torch.from_numpy(np.asarray(
                im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 127.5 - 1)[None] for im in chunk]).to(device)
            seqs = constrained_beam(model, xb, tok._id_to_token, tok.bos_id, tok.eos_id, beam=args.beam,
                                   max_len=max_len, grammar=gram, return_n=1, memory=model.encoder(xb))
            for entry in seqs:
                if entry and isinstance(entry[0], int):
                    entry = [entry]
                out.append(tok.decode(entry[0], strip_special=True) if entry else "")
            print(f"  {min(s + args.batch_size, len(images))}/{len(images)}", flush=True)
        return out

    def hit(p: str, g: str) -> bool:
        return bool(p) and (p == g or bool(same_glyph(p, g)))

    orig = encode([d["orig"] for d in data])
    swap = encode([d["swap"] for d in data])
    n = len(data)
    a_orig = sum(hit(p, d["gold"]) for p, d in zip(orig, data)) / n
    a_swap = sum(hit(p, d["gold_swap"]) for p, d in zip(swap, data)) / n
    keeps = sum(hit(p, d["gold"]) for p, d in zip(swap, data)) / n
    print(f"\nRESULT {Path(args.ckpt).stem} n={n}  orig={a_orig:.4f}  swap={a_swap:.4f}  keeps={keeps:.4f}")
    if args.dump:
        Path(args.dump).write_text(json.dumps(
            [{"char": d["char"], "op": d["op"], "gold": d["gold"], "gold_swap": d["gold_swap"],
              "orig_pred": p, "swap_pred": q} for d, p, q in zip(data, orig, swap)],
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {args.dump}")


if __name__ == "__main__":
    main()
