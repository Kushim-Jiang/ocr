"""Split Ext J errors into classes, because each class needs a different fix.

A single accuracy number cannot tell you what to do next: ``gly_raw 0.6518`` is
compatible with "the model looks at the wrong part of the image" and with "it
found every part but put them in the wrong place", and those two have nothing in
common except that both are wrong.  So every miss is assigned to one class:

``operand_swap``    the same parts, with the children of exactly one composite
                    reversed (top becomes bottom, left becomes right)
``same_parts``      the same multiset of leaf parts, arranged differently and not
                    a single swap
``parts_missing``   parts of the gold are absent from the prediction
``parts_extra``     the prediction invents parts
``parts_substituted`` same number of parts, a different set
``parts_mixed``     some parts missing, some invented
``unparsable``      either string fails to parse

For each class the report also says whether a correct IDS existed anywhere in
the beam, i.e. whether the error is a *ranking* failure (fixable by the decoder
choosing better among candidates it already produced) or a *search* failure (the
right answer was never produced at all).  Ranking failures have a known ceiling,
``beam4_rt``, so the split tells you the size of the prize.

``operand_swap`` is the class that the missing absolute position encoding in the
encoder predicts (training report section 4.6): if the memory is a multiset, the
model cannot tell ⿰ from ⿱.  The share of this class is therefore the check that
``--enc-pos`` is treating the defect it was added for.

Usage::

    python -m tools.error_taxonomy --checkpoint temp/gen/s2k_best.pt
    python -m tools.error_taxonomy --checkpoint temp/gen/s2k_best.pt --device cpu
    python -m tools.error_taxonomy --checkpoint temp/gen/s2k_best.pt \
        --dump temp/gen/s2k_best_extj.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import IDSComposite, IDSLeaf, parse_node_with_pos
from model.model import IDSOCRModel, model_kwargs_from_checkpoint
from model.tokenizer import IDSTokenizer
from tools.eval_gen import SimpleDS
from tools.grammar_decode import IdsGrammar, constrained_beam
from tools.target_set import canonical_form, render, same_glyph

CLASSES = (
    "correct",
    "operand_swap",
    "same_parts",
    "parts_missing",
    "parts_extra",
    "parts_substituted",
    "parts_mixed",
    "unparsable",
)


def leaf_seq(node) -> tuple[str, ...]:
    """Leaf parts of a tree, in reading order."""
    if isinstance(node, IDSLeaf):
        return (render(node),)
    if isinstance(node, IDSComposite):
        out: list[str] = []
        for child in node.children:
            out.extend(leaf_seq(child))
        return tuple(out)
    return (render(node),)


def swap_variants(node, cap: int = 24) -> set[str]:
    """Canonical strings of ``node`` with exactly one composite's children reversed.

    Reversal is the only arrangement change IDS can express at a single node,
    so "the parts are right but the layout is wrong" almost always means one of
    these.  The swap is applied *inside* the tree and the whole tree is rendered;
    rendering only the flipped subtree would produce a string that cannot equal
    the prediction, which is how the first version of this silently classified
    every nested swap as the vaguer ``same_parts``.
    """
    out: set[str] = set()

    def variants(n) -> list:
        found = []
        if not isinstance(n, IDSComposite):
            return found
        if len(n.children) >= 2:
            found.append(IDSComposite(n.operator, tuple(reversed(n.children)), n.bracket_param))
        for i, child in enumerate(n.children):
            for inner in variants(child):
                kids = list(n.children)
                kids[i] = inner
                found.append(IDSComposite(n.operator, tuple(kids), n.bracket_param))
        return found

    for tree in variants(node):
        if len(out) >= cap:
            break
        out.add(canonical_form(render(tree)))
    return out


def strict_parse(ids_str: str):
    """``parse_node``, but only when the whole string is consumed.

    ``parse_node`` stops at the first complete tree and ignores the rest, so
    ``⿰木又又`` parses as ``⿰木又``.  For a taxonomy that is the difference
    between "invented a part" and "wrote a well-formed string", so trailing
    input has to be rejected here even though the project metric tolerates it.
    """
    node, used = parse_node_with_pos(ids_str)
    if used != len(ids_str):
        raise ValueError(f"trailing input at {used} in {ids_str!r}")
    return node


def root_operator(ids_str: str) -> str:
    """The top-level operator of a label, or ``leaf`` when it is a bare part."""
    try:
        node = strict_parse(ids_str)
    except Exception:  # noqa: BLE001 - reported as its own class elsewhere
        return "unparsable"
    if isinstance(node, IDSComposite):
        return node.operator
    return "leaf"


def classify(pred: str, gold: str) -> str:
    """Assign one prediction against one gold label to a single class."""
    if pred == gold or same_glyph(pred, gold):
        return "correct"
    try:
        pn = strict_parse(pred)
        gn = strict_parse(gold)
    except Exception:  # noqa: BLE001
        return "unparsable"

    if canonical_form(pred) in swap_variants(gn):
        return "operand_swap"

    p_parts, g_parts = Counter(leaf_seq(pn)), Counter(leaf_seq(gn))
    if p_parts == g_parts:
        return "same_parts"

    missing, extra = g_parts - p_parts, p_parts - g_parts
    if missing and not extra:
        return "parts_missing"
    if extra and not missing:
        return "parts_extra"
    if sum(g_parts.values()) == sum(p_parts.values()):
        return "parts_substituted"
    return "parts_mixed"


def _vocab_for(ckpt: Path) -> Path:
    run = ckpt.stem.rsplit("_", 1)[0]
    for cand in (f"{run}_vocab.txt", "s1_vocab.txt"):
        path = ckpt.parent / cand
        if path.exists():
            return path
    raise SystemExit(f"no vocabulary for {ckpt.name}")


@torch.no_grad()
def collect(
    ckpt_path: Path,
    max_samples: int,
    beam: int,
    batch_size: int,
    device: torch.device,
) -> list[dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(_vocab_for(ckpt_path))
    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        **model_kwargs_from_checkpoint(ck),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    size = args.get("image_size", 128)
    max_len = args.get("max_seq_len", 96)
    root = Path("data_hi") if size >= 128 else Path("data_codecharts")
    rows = [
        json.loads(line)
        for line in (root / "labels_extj.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if max_samples:
        rows = rows[:max_samples]
    grammar = IdsGrammar(tok._id_to_token, tok.eos_id)

    out: list[dict] = []
    i = 0
    for images, golds in DataLoader(
        SimpleDS(rows, root / "images", size), batch_size=batch_size, num_workers=2
    ):
        images = images.to(device)
        seqs = constrained_beam(
            model, images, tok._id_to_token, tok.bos_id, tok.eos_id, beam=beam,
            max_len=max_len, grammar=grammar, return_n=beam, memory=model.encoder(images),
        )
        for cands, gold in zip(seqs, golds):
            if cands and isinstance(cands[0], int):
                cands = [cands]
            texts = [tok.decode(c, strip_special=True) for c in cands]
            pred = texts[0]
            out.append(
                {
                    "idx": i,
                    "file": rows[i]["file"],
                    "pred": pred,
                    "gold": gold,
                    "class": classify(pred, gold),
                    "in_beam": any(t and same_glyph(t, gold) for t in texts),
                    "gold_root": root_operator(gold),
                    "pred_root": root_operator(pred),
                }
            )
            i += 1
    return out


def report(rows: list[dict], examples: int, beam: int = 4) -> None:
    n = len(rows)
    counts = Counter(r["class"] for r in rows)
    ranked = Counter(r["class"] for r in rows if r["class"] != "correct" and r["in_beam"])
    errors = n - counts.get("correct", 0)

    print(f"\n{'class':20s} {'count':>6s} {'share':>7s} {'in beam':>8s} {'rank-fixable':>12s}")
    for name in CLASSES:
        c = counts.get(name, 0)
        if name == "correct":
            print(f"{name:20s} {c:6d} {c / n:7.3f} {'—':>8s} {'—':>12s}")
            continue
        share = ranked.get(name, 0) / c if c else 0.0
        print(f"{name:20s} {c:6d} {c / n:7.3f} {ranked.get(name, 0):8d} {share:12.3f}")

    in_beam = sum(1 for r in rows if r["in_beam"])
    print(f"\ntop-1 {counts.get('correct', 0) / n:.4f}   beam-{beam} hit {in_beam / n:.4f}   "
          f"errors {errors}, of which a correct IDS exists in the beam "
          f"{sum(ranked.values())} ({sum(ranked.values()) / max(1, errors):.3f} of errors)")

    print("\nby gold root operator:")
    print(f"{'root':10s} {'n':>6s} {'correct':>8s}")
    by_root = Counter(r["gold_root"] for r in rows)
    for op, c in by_root.most_common():
        ok = sum(1 for r in rows if r["gold_root"] == op and r["class"] == "correct")
        print(f"{op:10s} {c:6d} {ok / c:8.3f}")

    conf = Counter(
        (r["gold_root"], r["pred_root"]) for r in rows if r["class"] != "correct"
    )
    print("\ntop root confusions (gold -> pred):")
    for (g, p), c in conf.most_common(8):
        print(f"  {g} -> {p}  {c}")

    if examples:
        print("\nexamples:")
        shown = 0
        for r in rows:
            if r["class"] in ("operand_swap", "same_parts") and shown < examples:
                print(f"  [{r['class']}] {r['gold']}\n         -> {r['pred']}")
                shown += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="temp/gen/s2k_best.pt")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = full 4,405 holdout")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="", help="'' = cuda when available, else cpu")
    ap.add_argument("--examples", type=int, default=6)
    ap.add_argument("--dump", default="", help="write every prediction as JSONL here")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}  checkpoint {args.checkpoint}", flush=True)

    rows = collect(Path(args.checkpoint), args.max_samples, args.beam, args.batch_size, device)
    report(rows, args.examples, args.beam)
    if args.dump:
        Path(args.dump).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        print(f"\n-> {args.dump}")


if __name__ == "__main__":
    main()
