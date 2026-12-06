"""Build character-level ("compact") training labels + vocabulary.

The WS2024 gold is character-level (``⿰口復``); every current training label is
fully resolved to strokes (``⿰口⿱…``).  This writes targets at the level the
dictionary records each part: a part whose character occurs in the training
inventory is named, a part outside it is spelled out with its stroke label.  The
result is one consistent economical dialect, and a vocabulary large enough to
name the parts.

Outputs:
  data_codecharts/labels_compact.jsonl
  temp/gen/compact_vocab.txt
  temp/gen/compact_init.pt          (vitnest2 with the resized vocab)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REPO = Path(r"D:\Github\ocr")
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from idsparser.parser import (  # noqa: E402
    parse_node, IDSComposite, IDSLeaf, IDSPrimitive, IDSRef, IDSBracket,
)

MIN_UNIT = 8
BASE_VOCAB = REPO / "temp/gen/vitnest2_vocab.txt"
CKPT = REPO / "temp/gen/vitnest2_best.pt"
OUT_LABELS = REPO / "data_codecharts/labels_compact.jsonl"
OUT_VOCAB = REPO / "temp/gen/compact_vocab.txt"
OUT_CKPT = REPO / "temp/gen/compact_init.pt"


def leaves(node, out):
    if isinstance(node, IDSComposite):
        for kid in node.children:
            leaves(kid, out)
    elif isinstance(node, IDSLeaf):
        out.append(node.char + (node.suffix or ""))
    return out


def rebuild(node, inventory, stroke_of):
    """Name a leaf when the inventory has it, otherwise splice its stroke label."""
    if isinstance(node, IDSComposite):
        return node.operator + "".join(rebuild(c, inventory, stroke_of) for c in node.children)
    if isinstance(node, IDSLeaf):
        unit = node.char + (node.suffix or "")
        if node.suffix or unit in inventory:
            return str(node)
        st = stroke_of.get(node.char)
        return st if st else str(node)
    if isinstance(node, (IDSPrimitive, IDSRef, IDSBracket)):
        return str(node)
    return str(node)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top-k", type=int, default=0,
                    help="build the inventory from the K most frequent training units "
                         "(0 = use the MIN_UNIT frequency floor)")
    ap.add_argument("--tag", default="compact",
                    help="output tag: labels_<tag>.jsonl, <tag>_vocab.txt, <tag>_init.pt")
    ap.add_argument("--base-vocab", type=Path, default=BASE_VOCAB)
    ap.add_argument("--init-ckpt", type=Path, default=CKPT)
    args = ap.parse_args()
    out_labels = REPO / "data_codecharts" / f"labels_{args.tag}.jsonl"
    out_vocab = REPO / "temp/gen" / f"{args.tag}_vocab.txt"
    out_ckpt = REPO / "temp/gen" / f"{args.tag}_init.pt"

    rows = [json.loads(line) for line in
            (REPO / "data_codecharts/labels_c150.jsonl").read_text(encoding="utf-8").splitlines() if line]
    print(f"rows {len(rows)}")

    lv1: dict[str, str] = {}
    for line in (REPO / "ids/ids_lv1.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            parts = line.split("\t")
            if len(parts) > 1 and parts[1].strip():
                lv1[parts[0]] = parts[1].strip()

    stroke_of: dict[str, str] = {}
    for r in rows:
        stroke_of.setdefault(r["composed"], r["ids"])

    counts: Counter = Counter()
    for r in rows:
        s = lv1.get(r["composed"])
        if not s:
            continue
        try:
            counts.update(leaves(parse_node(s), []))
        except Exception:  # noqa: BLE001
            continue
    if args.top_k:
        inventory = {u for u, _ in counts.most_common(args.top_k) if len(u) >= 1}
        print(f"inventory {len(inventory)} units (top {args.top_k} by training frequency)")
    else:
        inventory = {u for u, n in counts.items() if n >= MIN_UNIT and len(u) >= 1}
        print(f"inventory {len(inventory)} units (freq >= {MIN_UNIT})")

    out = []
    for r in rows:
        s = lv1.get(r["composed"])
        if not s:
            continue
        try:
            text = rebuild(parse_node(s), inventory, stroke_of)
        except Exception:  # noqa: BLE001
            continue
        out.append({"file": r["file"], "ids": text, "composed": r["composed"]})
    print(f"compact rows {len(out)}")
    out_labels.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n",
                          encoding="utf-8")

    # vocabulary: keep every existing token id (so the checkpoint's rows line up),
    # then append the new component units in a deterministic order.
    base = [ln for ln in args.base_vocab.read_text(encoding="utf-8").splitlines() if ln != ""]
    have = set(base)
    extra = sorted(u for u in inventory if u not in have)
    vocab = base + extra
    out_vocab.write_text("\n".join(vocab), encoding="utf-8")
    print(f"vocab {len(base)} -> {len(vocab)} (+{len(extra)})")

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    n_old, dim = sd["decoder.token_embed.weight"].shape
    n_new = len(vocab)
    for key, shape in (("decoder.token_embed.weight", (n_new, dim)),
                       ("decoder.lm_head.weight", (n_new, dim))):
        w = torch.empty(shape)
        torch.nn.init.normal_(w, std=0.02)
        w[:n_old] = sd[key]
        sd[key] = w
    b = torch.zeros(n_new)
    b[:n_old] = sd["decoder.lm_head.bias"]
    sd["decoder.lm_head.bias"] = b
    ck["vocab_size"] = n_new
    ck["args"]["vocab"] = str(out_vocab)
    ck["args"]["labels"] = str(out_labels.name)
    torch.save(ck, out_ckpt)
    print(f"resized checkpoint -> {out_ckpt}  ({n_old} -> {n_new} rows)")


if __name__ == "__main__":
    main()
