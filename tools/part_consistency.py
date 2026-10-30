"""Does the model's whole-glyph output agree with its own part-level output?

The training signal never states the two relations the task actually depends on:

* **equivalence** -- ``⿰木对`` and ``⿰木⿰又寸`` are the same description;
* **decomposition** -- the part written as ``对`` is the thing whose own image is
  labelled ``⿰又寸``.

The model can only infer them from the fact that different glyphs' labels share
subtrees.  Whether it did is measurable without any new data: take an Ext J glyph
whose gold is ``⿰AB`` with single-character parts, and ask three questions.

1. Does the model get the whole glyph right?
2. Does the model get each part right *on the part's own image*?  This is the
   isolated-component recognition rate of the generative model itself, the number
   that ``p ** n_leaves`` needs to be high for the whole to be high.
3. When it writes the whole, does each child slot agree with what it would say for
   that part alone?  Agreement is compared **glyph-equivalently**, because writing
   ``⿰木⿰又寸`` for the right-hand ``对`` is still the same part.

The split matters because the two failures have opposite fixes:

* low (2) but high (3) -- it reads parts consistently but cannot recognise them:
  a perception/capacity problem.
* high (2) but low (3) -- it recognises parts in isolation and then writes a
  different part in context: the part-whole relation is not learned, and no amount
  of capacity fixes that.

Usage::

    python -m tools.part_consistency --checkpoint temp/gen/style1_best.pt --n 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import IDSComposite, IDSLeaf, parse_node_with_pos
from model.model import IDSOCRModel, model_kwargs_from_checkpoint
from model.tokenizer import IDSTokenizer
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.target_set import same_glyph
from tools.train_gen import style_tag

BINARY = {"⿰", "⿱", "⿴", "⿵", "⿶", "⿷", "⿸", "⿹", "⿺", "⿻"}


def strict_parse(s: str):
    node, used = parse_node_with_pos(s)
    if used != len(s):
        raise ValueError(f"trailing input in {s!r}")
    return node


def build_image_index(img_dir: Path) -> dict[str, dict[str, Path]]:
    """``char -> style -> path``.  One pass over the directory, then dict lookups."""
    index: dict[str, dict[str, Path]] = {}
    for p in img_dir.glob("*.png"):
        stem = p.stem
        if "_" not in stem:
            continue
        ch, _, style = stem.rpartition("_")
        if len(ch) != 1:
            continue
        index.setdefault(ch, {}).setdefault(style, p)
    return index


def build_label_index(path: Path) -> dict[str, str]:
    """``char -> its own stored IDS label``, so a part's image has a gold string."""
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        e = json.loads(line)
        ch = e.get("composed")
        if ch and len(ch) == 1 and ch not in out and e.get("ids"):
            out[ch] = e["ids"]
    return out


@torch.no_grad()
def decode(model, tok, gram, imgs, device, max_len: int, beam: int) -> list[str]:
    seqs = constrained_beam(
        model, imgs, tok._id_to_token, tok.bos_id, tok.eos_id, beam=beam,
        max_len=max_len, grammar=gram, return_n=1,
    )
    out = []
    for cand in seqs:
        if cand and isinstance(cand[0], list):
            cand = cand[0]
        out.append(tok.decode(cand, strip_special=True))
    return out


def slots(pred: str) -> tuple[str, list[str]] | None:
    """``(operator, children)`` of a prediction, or ``None`` if it is not a binary tree."""
    try:
        node = strict_parse(pred)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(node, IDSComposite) or len(node.children) != 2:
        return None
    kids = []
    for c in node.children:
        from tools.target_set import render

        kids.append(render(c))
    return node.operator, kids


def _is_bare(s: str) -> bool:
    """Is *s* a single leaf (one character, optionally suffixed)?

    The distinction carries the whole point of the probe: ``人`` and
    ``[-#(P)#(N)]`` are both valid descriptions of that part, so a model that
    writes one in context and the other in isolation is not inconsistent -- it
    chose a different *granularity*.  ``same_glyph`` cannot compare across those
    two forms (it works over composites and leaves, not stroke chains), so the
    two cases have to be counted separately or the tool reports a false failure.
    """
    try:
        node = strict_parse(s)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(node, IDSLeaf)


def _is_stroke_chain(s: str) -> bool:
    """A ``[#(P)#(N)]``-style stroke decomposition, which ``same_glyph`` cannot compare."""
    return s.startswith("[")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="temp/gen/style1_best.pt")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--beam", type=int, default=1, help="1 = deterministic greedy, for a clean diff")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--device", default="")
    ap.add_argument("--examples", type=int, default=6)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(Path("temp/gen/s1_vocab.txt"))
    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        **model_kwargs_from_checkpoint(ck),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    size = a.get("image_size", 128)
    max_len = a.get("max_seq_len", 96)
    root = Path("data_hi")
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)
    print("indexing images and labels ...", flush=True)
    index = build_image_index(root / "images")
    labels = build_label_index(root / "labels_c150.jsonl")

    rows = [
        json.loads(line)
        for line in (root / "labels_extj.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    cases = []
    for r in rows:
        try:
            node = strict_parse(r["ids"])
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(node, IDSComposite) or node.operator not in BINARY:
            continue
        kids = node.children
        if len(kids) != 2 or any(not isinstance(k, IDSLeaf) or k.suffix for k in kids):
            continue
        chars = [k.char for k in kids]
        if any(c not in labels or c not in index for c in chars):
            continue
        style = style_tag(r["file"])
        paths = [(index[c].get(style) or next(iter(index[c].values()))) for c in chars]
        cases.append({"row": r, "op": node.operator, "chars": chars, "paths": paths})
        if args.n and len(cases) >= args.n:
            break

    n = len(cases)
    print(f"cases {n}  (Ext J glyphs that are a binary composite of single-character parts)")

    whole_ok = root_ok = slots_ok = alone_ok = alone_bare = inctx_bare = agree = 0
    alone_chain = 0
    disagree_examples: list[tuple[str, str, list[str], list[str]]] = []
    for start in range(0, n, args.batch_size):
        chunk = cases[start : start + args.batch_size]
        whole_imgs = torch.stack([
            tf(Image.open(root / "images" / c["row"]["file"]).convert("L")) for c in chunk
        ]).to(device)
        part_imgs = torch.stack([
            tf(Image.open(p).convert("L")) for c in chunk for p in c["paths"]
        ]).to(device)
        preds_whole = decode(model, tok, gram, whole_imgs, device, max_len, args.beam)
        preds_parts = decode(model, tok, gram, part_imgs, device, max_len, args.beam)
        for i, c in enumerate(chunk):
            gold = c["row"]["ids"]
            pw = preds_whole[i]
            pa, pb = preds_parts[2 * i], preds_parts[2 * i + 1]
            whole_ok += same_glyph(pw, gold)

            # (1) did it name the right parts?  Granularity-tolerant on purpose:
            # writing ⿻十人 for the 木 slot is still naming 木.
            got = slots(pw)
            if got and got[0] == c["op"]:
                root_ok += 1
                good = same_glyph(got[1][0], c["chars"][0]) and same_glyph(got[1][1], c["chars"][1])
                slots_ok += good
                inctx_bare += sum(1 for kid in got[1] if _is_bare(kid))
                # (2) is each slot the description the model itself would give for
                # that part's image?  This is the "same relation both ways" check.
                agree += same_glyph(got[1][0], pa) and same_glyph(got[1][1], pb)
                if not good and len(disagree_examples) < args.examples:
                    disagree_examples.append((pw, gold, [pa, pb], c["chars"]))
            elif len(disagree_examples) < args.examples:
                disagree_examples.append((pw, gold, [pa, pb], c["chars"]))

            # (3) the part on its own image: named directly, and described fully?
            for ch, pp in ((c["chars"][0], pa), (c["chars"][1], pb)):
                alone_ok += same_glyph(pp, ch)
                alone_bare += _is_bare(pp)
                alone_chain += _is_stroke_chain(pp)

    print(f"\nwhole glyph correct                      {whole_ok / n:.4f}  ({whole_ok}/{n})")
    print(f"root operator right                      {root_ok / n:.4f}  ({root_ok}/{n})")
    print(f"both child slots name the right part     {slots_ok / n:.4f}  ({slots_ok}/{n})"
          f"   <- this is the parts_substituted error class")
    print(f"\npart on its own image == that character  {alone_ok / (2 * n):.4f}  "
          f"({alone_ok}/{2 * n})")
    print(f"  ...written as a bare character         {alone_bare / (2 * n):.4f}")
    print(f"  ...written as a stroke chain (not comparable by same_glyph) "
          f"{alone_chain / (2 * n):.4f}")
    print(f"  ...in context, slot is a bare character {inctx_bare / (2 * n):.4f}")
    print(f"whole output agrees with its own parts    {agree / n:.4f}  ({agree}/{n})")

    if disagree_examples:
        print("\nexamples (whole -> what the model says for those parts alone):")
        for pw, gold, parts, chars in disagree_examples:
            print(f"  pred {pw}\n  gold {gold}\n  own part preds {list(zip(chars, parts))}")


if __name__ == "__main__":
    main()
