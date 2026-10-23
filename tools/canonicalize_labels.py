"""Build variant-agnostic, per-character canonical IDS labels.

The dataset renders every character in several glyph variants (``_G``, ``_T``,
``_J`` …).  The current label file derives each image's target from that
variant's own IDS entry, so **the same character gets up to N different
targets** — differing only in variant suffixes (``乚.`` vs ``乚w``) or in how
the IDS happens to be bracketed.  53% of all samples sit in such a group.

For OCR that is pure label noise: the downstream consumer only wants the
character, and the model spends most of its capacity learning to discriminate
glyph *styles* instead of shapes.

This tool rewrites the label file so that every image of a character shares one
canonical target:

1. resolve each existing label to component level (as before);
2. strip leaf suffixes (variant markers) — they are not part of the character;
3. pick the most frequent remaining tree per character (shortest on ties).

Optionally it also emits a stroke-level version of the same canonical targets,
so component-level and stroke-level vocabularies can be compared on identical
ground truth.

Usage::

    python -m tools.canonicalize_labels --components top1000 \
        --out labels_canon.jsonl --stroke-out labels_canon_stroke.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import IDSComposite, IDSLeaf, IDSParseError, IDSPrimitive, IDSRef, parse_node
from tools.decompose_strokes import decompose_ids_strokes
from tools.partial_resolve import load_top_components, resolve_partial


def strip_suffixes(node):
    """Drop leaf variant suffixes, keep structure, operators and primitives."""
    if isinstance(node, IDSLeaf):
        return IDSLeaf(node.char)
    if isinstance(node, IDSComposite):
        return IDSComposite(node.operator, tuple(strip_suffixes(c) for c in node.children), node.bracket_param)
    return node


def render(node) -> str:
    """Render a tree to a suffix-free IDS string (no whitespace)."""
    if isinstance(node, IDSLeaf):
        return node.char
    if isinstance(node, IDSComposite):
        r = node.operator
        if node.bracket_param:
            r += f"[{node.bracket_param}]"
        return r + "".join(render(c) for c in node.children)
    if isinstance(node, IDSPrimitive):
        return f"#({node.params})"
    if isinstance(node, IDSRef):
        return f"{{{node.ref}}}"
    return str(node)


def _lookup(db, leaf: IDSLeaf):
    """Return the DB expressions for a leaf, trying every variant key."""
    char = leaf.char
    suffix = leaf.suffix
    keys = []
    if suffix:
        keys.append(char + suffix)
    keys += [char + "*", char + ".", char + "S", char]
    for k in keys:
        exprs = db._data.get(k)
        if exprs:
            return exprs
    return None


def fully_resolve(node, db, depth: int = 200, _seen: frozenset = frozenset()) -> str:
    """Resolve a component tree down to stroke primitives and render it."""
    if depth <= 0:
        return render(node)
    if isinstance(node, IDSLeaf):
        exprs = _lookup(db, node)
        if not exprs or node.char in _seen:
            return render(node)
        inner = frozenset(_seen | {node.char})
        best = None
        for expr in exprs:
            r = fully_resolve(expr.node, db, depth - 1, inner)
            if best is None or len(r) < len(best):
                best = r
        return best if best is not None else render(node)
    if isinstance(node, IDSComposite):
        r = node.operator
        if node.bracket_param:
            r += f"[{node.bracket_param}]"
        return r + "".join(fully_resolve(c, db, depth - 1, _seen) for c in node.children)
    return render(node)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels.jsonl")
    ap.add_argument(
        "--components",
        default="top150",
        choices=["top150", "top1000", "none"],
        help="top150 measured best; top1000 (the old default) is far past the "
        "point where component classes become learnable",
    )
    ap.add_argument("--components-file", default=None, help="Override the component unit list")
    ap.add_argument("--out", default="labels_canon.jsonl")
    ap.add_argument("--stroke-out", default="labels_canon_stroke.jsonl")
    args = ap.parse_args()

    root = Path(args.data_root)
    components = set()
    if args.components == "top150":
        components = (
            load_top_components(args.components_file)
            if args.components_file
            else load_top_components("data/top150_components.txt")
        )
    elif args.components == "top1000":
        components = (
            load_top_components(args.components_file)
            if args.components_file
            else load_top_components()
        )
    print(f"{len(components)} component units")

    rows = []
    for line in (root / args.labels).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        e = json.loads(line)
        if e.get("ids"):
            rows.append(e)

    from idsparser import load_ids

    db = load_ids("ids/ids_lv0.txt")

    # 1) resolve to component level and strip variant suffixes
    variants: dict[str, Counter] = defaultdict(Counter)
    unresolved = 0
    for e in tqdm(rows, desc="Canonicalising"):
        try:
            node = parse_node(e["ids"])
        except IDSParseError:
            continue
        trees = resolve_partial(node, db, components)
        if not trees:
            unresolved += 1
            continue
        forms = {render(strip_suffixes(t)) for t in trees}
        variants[e["composed"]].update(forms)

    # 2) one canonical target per character: most frequent, then shortest
    canonical = {
        ch: max(forms.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
        for ch, forms in variants.items()
    }
    print(f"{len(canonical)} characters, {unresolved} labels could not be resolved")

    # 3) emit both granularities with identical character coverage
    stroke_targets = {ch: decompose_ids_strokes(fully_resolve(parse_node(ids), db)) for ch, ids in tqdm(canonical.items(), desc="Strokes")}

    out = root / args.out
    with open(out, "w", encoding="utf-8") as f:
        for e in rows:
            if e["composed"] in canonical:
                f.write(
                    json.dumps(
                        {"file": e["file"], "ids": canonical[e["composed"]], "composed": e["composed"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"wrote {out}")

    stroke_out = root / args.stroke_out
    with open(stroke_out, "w", encoding="utf-8") as f:
        for e in rows:
            if e["composed"] in canonical:
                f.write(
                    json.dumps(
                        {"file": e["file"], "ids": stroke_targets[e["composed"]], "composed": e["composed"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"wrote {stroke_out}")

    import statistics

    cl = [len(canonical[c]) for c in canonical]
    sl = [len(stroke_targets[c]) for c in canonical]
    print(f"component target len: mean {statistics.mean(cl):.1f} max {max(cl)}")
    print(f"stroke    target len: mean {statistics.mean(sl):.1f} max {max(sl)}")
    print(f"distinct component targets: {len(set(canonical.values()))}")
    print(f"distinct stroke targets   : {len(set(stroke_targets.values()))}")

    # 4) report the noise we removed
    per_char = Counter()
    for e in rows:
        per_char[e["composed"]] += 1
    dup = sum(1 for c in canonical if per_char[c] > 1)
    print(f"characters with >1 image (now share one target): {dup}")


if __name__ == "__main__":
    main()
