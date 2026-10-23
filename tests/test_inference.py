"""
Inference test: load 10 SVG test images → render to 128×128 PNG →
run through IDS OCR model → decode output → print.

Usage::

    python -m tests.test_inference
"""

import sys, io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cairosvg
import torch
from PIL import Image
from torchvision import transforms

from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer


def svg_to_image(svg_path: Path, size: int = 128) -> Image.Image:
    """Convert SVG to white-background black-text grayscale image."""
    # Render SVG to RGBA (black strokes on transparent background)
    png_data = cairosvg.svg2png(
        url=str(svg_path),
        output_width=size,
        output_height=size,
    )
    rgba = Image.open(io.BytesIO(png_data)).convert("RGBA")

    # Composite onto white background
    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    composite = Image.alpha_composite(white_bg, rgba)

    # Convert to grayscale (white bg, black text)
    return composite.convert("L")


ROOT = Path(__file__).resolve().parent.parent


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Paths ──
    tests_dir = ROOT / "tests"
    data_dir = tests_dir / "data"
    # Prefer the latest semantic-loss checkpoint, fall back to baseline.
    ckpt_path = ROOT / "checkpoints" / "ids_ocr_semantic_best.pt"
    if not ckpt_path.exists():
        ckpt_path = ROOT / "checkpoints" / "ids_ocr_baseline_best.pt"
    vocab_path = ROOT / "data" / "vocab.txt"

    # ── Tokenizer ──
    tokenizer = IDSTokenizer.load_vocab(vocab_path)
    print(f"Vocab size: {tokenizer.vocab_size}")

    # ── Model ──
    model = IDSOCRModel(
        vocab_size=tokenizer.vocab_size,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        pad_id=tokenizer.pad_id,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint (epoch {ckpt.get('epoch', '?')})")

    # ── Transform ──
    transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    # ── Process each SVG ──
    svg_files = sorted((ROOT / "tests/data").glob("*.svg"))
    print(f"\nFound {len(svg_files)} SVG files\n")

    for svg_path in svg_files:
        # Convert SVG → PIL
        img = svg_to_image(svg_path)
        tensor = transform(img).unsqueeze(0).to(device)  # (1, 1, 128, 128)

        # Inference
        with torch.no_grad():
            token_ids = model.generate(tensor, max_len=64)[0]  # (L,)

        # Decode
        ids_str = tokenizer.decode(token_ids.tolist(), strip_special=True)

        # Simplify the stroke-level IDS back toward characters
        simplified = _simplify_ids(ids_str)
        print(f"  {svg_path.name:20s} → {simplified}")


# ── Progressive IDS simplification ────────────────────────────────────

_simplify_cache: dict[str, str] | None = None
# DB for resolving leaf chars during two-pass simplification
_resolve_db = None


def _char_from_key(key: str) -> str:
    """Extract the CJK character from a database key (strip ASCII suffix)."""
    char = key
    while len(char) > 1 and char[-1].isascii():
        char = char[:-1]
    return char


def _build_simplify_cache():
    """Build multi-level cache: IDS tree string → character name.

    Includes raw, partially-resolved, and fully-resolved tree strings
    from lv0 (+ lv1, lv2), enabling progressive simplification.
    Also stores a reference DB for two-pass leaf resolution.
    """
    global _simplify_cache, _resolve_db
    if _simplify_cache is not None:
        return
    from idsparser.parser import load_ids, _node_to_tree_str, IDSLeaf, IDSComposite, IDSPrimitive

    _simplify_cache = {}

    def _to_partial(node):
        """Replace single-stroke leaf chars (丶一丨 etc.) with #(...) primitives."""
        if isinstance(node, IDSLeaf):
            for tree in db.resolve(node.char + "."):
                resolved = _node_to_tree_str(tree)
                if resolved.startswith("#"):
                    return IDSPrimitive(resolved[2:-1])  # strip #(...)
            return node
        if isinstance(node, IDSComposite):
            kids = [_to_partial(c) for c in node.children]
            if all(a is b for a, b in zip(kids, node.children)):
                return node
            return IDSComposite(node.operator, kids, node.bracket_param)
        return node

    for level in ["lv0", "lv1", "lv2"]:
        path = ROOT / "ids" / f"ids_{level}.txt"
        if not path.exists():
            continue
        db = load_ids(str(path))
        if _resolve_db is None:
            _resolve_db = db
        # Phase 1: base keys (. or * suffix) — all forms
        base_keys = [k for k in db._data if k.endswith(".") or k.endswith("*")]
        # Phase 2: variant keys — only resolved forms (step 3)
        variant_keys = [k for k in db._data if k not in base_keys]

        for key in base_keys:
            char = _char_from_key(key)
            for expr in db.get(key) or []:
                raw = _node_to_tree_str(expr.node)
                _simplify_cache.setdefault(raw, char)
                partial = _to_partial(expr.node)
                p_str = _node_to_tree_str(partial)
                if p_str != raw:
                    _simplify_cache.setdefault(p_str, char)
            for tree in db.resolve(key):
                s = _node_to_tree_str(tree)
                _simplify_cache.setdefault(s, char)

        # Phase 2: variant keys — only add resolved forms that aren't
        # already covered by base forms (checked via setdefault).
        for key in variant_keys:
            char = _char_from_key(key)
            for tree in db.resolve(key):
                s = _node_to_tree_str(tree)
                if s not in _simplify_cache:
                    _simplify_cache[s] = char


def _bracket_content_to_primitive(content: str) -> str:
    """Convert bracket content (e.g. ``-#(S)#(HS)``) to a ``#(...)`` string.

    Reverses ``decompose_primitive()``: maps stroke codes back to CJK
    stroke characters.

    Example:
        ``-#(S)#(HS)``  →  ``#(-丨𠃍)``
    """
    from tools.decompose_strokes import _CODE_TO_STROKE

    result_chars: list[str] = []
    i = 0
    while i < len(content):
        if content[i] == "#":
            j = content.index(")", i) + 1
            code = content[i + 2 : j - 1]
            stroke_char = _CODE_TO_STROKE.get(code)
            if stroke_char is not None:
                result_chars.append(stroke_char)
            else:
                result_chars.append(content[i:j])
            i = j
        else:
            result_chars.append(content[i])
            i += 1
    return "#(" + "".join(result_chars) + ")"


def _ids_str_undo_brackets(ids_str: str) -> str:
    """Convert all ``[...]`` in a model-output IDS string to ``#(...)`` primitives.

    Legacy helper: the parser now distinguishes stroke-chain groups from
    operator bracket parameters (``[1:]``), so this conversion is no longer
    applied by :func:`_simplify_ids`.  It is kept for callers that need the
    stroke-level ``#(...)`` form.
    """
    result: list[str] = []
    i = 0
    while i < len(ids_str):
        if ids_str[i] == "[":
            # Find matching ]
            depth = 1
            j = i + 1
            while j < len(ids_str) and depth > 0:
                if ids_str[j] == "[":
                    depth += 1
                elif ids_str[j] == "]":
                    depth -= 1
                j += 1
            content = ids_str[i + 1 : j - 1]
            result.append(_bracket_content_to_primitive(content))
            i = j
        else:
            result.append(ids_str[i])
            i += 1
    return "".join(result)


def _simplify_ids(ids_str: str) -> str:
    """Progressively simplify a stroke-level IDS toward shorter forms.

    Recursively replaces primitive sub-trees with their character names
    from the lv0 database, shortening the string at each step.
    """
    from idsparser.parser import (
        parse_node,
        _node_to_tree_str,
        IDSLeaf,
        IDSComposite,
        IDSPrimitive,
    )

    _build_simplify_cache()

    def _walk(node):
        """Walk tree bottom-up, collapsing known sub-trees to characters."""
        if isinstance(node, IDSLeaf):
            return node
        if isinstance(node, IDSPrimitive):
            return node
        if isinstance(node, IDSComposite):
            # Recurse into children
            collapsed = tuple(_walk(c) for c in node.children)
            new_node = IDSComposite(
                operator=node.operator,
                children=collapsed,
                bracket_param=node.bracket_param,
            )
            s = _node_to_tree_str(new_node)
            if s in _simplify_cache:
                return IDSLeaf(_simplify_cache[s])
            return new_node
        return node

    def _resolve_tree(node):
        """Resolve all IDSLeaf nodes to their stroke-level form,
        building a fully-resolved IDS tree."""
        from idsparser.parser import IDSPrimitive as _P

        if isinstance(node, IDSLeaf):
            if _resolve_db is not None:
                # Prefer the leaf's own variant; fall back to the base form.
                for key in (node.char + (node.suffix or "*"), node.char + ".", node.char + "*"):
                    trees = _resolve_db.resolve(key)
                    if trees:
                        return _resolve_tree(trees[0])
            return node
        if isinstance(node, IDSPrimitive):
            return node
        if isinstance(node, IDSComposite):
            kids = tuple(_resolve_tree(c) for c in node.children)
            return IDSComposite(node.operator, kids, node.bracket_param)
        return node

    # Stroke variants for fuzzy matching — CJK stroke chars.
    # These are commonly confused by OCR models (dot↔right-falling etc.).
    _STROKE_VARIANTS: dict[str, list[str]] = {
        "\u4e36": ["\u4e40"],  # 丶 (dot) ↔ 乀 (right-falling)
        "\u4e40": ["\u4e36"],
        "\u4e3f": ["\u31c0"],  # 丿 (left-falling) ↔ ㇀ (rising)
        "\u31c0": ["\u4e3f"],
    }

    def _stroke_variant_match(tree_str: str) -> str | None:
        """Try matching *tree_str* against cache after substituting
        common stroke variants within #(...) primitives.

        Only applies when the tree string is purely stroke-level
        (all CJK chars are inside #() primitives), so it won't
        replace chars that already simplified correctly.
        """
        import re

        primitives_in = re.findall(r"#\([^)]+\)", tree_str)
        for prim in primitives_in:
            content = prim[2:-1]
            for pos, ch in enumerate(content):
                variants = _STROKE_VARIANTS.get(ch)
                if not variants:
                    continue
                for v in variants:
                    alt_content = content[:pos] + v + content[pos + 1 :]
                    alt_prim = f"#({alt_content})"
                    alt_tree = tree_str.replace(prim, alt_prim, 1)
                    if alt_tree in _simplify_cache:
                        return _simplify_cache[alt_tree]
        return None

    def _walk_resolve(node):
        """Second-pass walk: for composites not found in cache,
        fully resolve all leaf chars to their stroke-level form
        and retry.  Also attempts stroke-variant fuzzy matching."""
        if isinstance(node, IDSLeaf):
            return node
        if isinstance(node, IDSPrimitive):
            return node
        if isinstance(node, IDSComposite):
            collapsed = tuple(_walk_resolve(c) for c in node.children)
            new_node = IDSComposite(
                operator=node.operator,
                children=collapsed,
                bracket_param=node.bracket_param,
            )
            s = _node_to_tree_str(new_node)
            if s in _simplify_cache:
                return IDSLeaf(_simplify_cache[s])
            # Not found — retry with leaf chars fully resolved to strokes
            resolved = _resolve_tree(new_node)
            rs = _node_to_tree_str(resolved)
            if rs in _simplify_cache:
                return IDSLeaf(_simplify_cache[rs])
            # Still not found — try stroke-variant fuzzy match
            match = _stroke_variant_match(rs)
            if match is not None:
                return IDSLeaf(match)
            return new_node
        return node

    # If parse fails (e.g. spurious leading ⿱ or trailing incomplete
    # operator), try alternate prefixes/suffixes.
    node = None
    candidates = [ids_str]
    # Try stripping leading operators one at a time
    i = 0
    while i < len(ids_str):
        from idsparser.parser import ALL_IDCS

        if ids_str[i] in ALL_IDCS:
            candidates.append(ids_str[i + 1 :])
            i += 1
        else:
            break
    # Try stripping trailing tokens one at a time
    for end in range(len(ids_str), 0, -1):
        prefix = ids_str[:end]
        if prefix not in candidates:
            candidates.append(prefix)
    # Remove duplicates preserving order
    seen: set[str] = set()
    candidates = [c for c in candidates if not (c in seen or seen.add(c))]

    for candidate in candidates:
        try:
            node = parse_node(candidate)
            break
        except Exception:
            continue

    if node is None:
        return ids_str

    # Pass 1: normal bottom-up simplification
    simplified = _walk(node)
    # Pass 2: resolve remaining leaf chars and try again
    simplified2 = _walk_resolve(simplified)
    result = _node_to_tree_str(simplified2)
    return result


if __name__ == "__main__":
    main()
