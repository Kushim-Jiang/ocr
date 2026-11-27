"""Add an expression-level lv0 → lv1 normalizer.

The existing :func:`normalise_text` projects whole level *files* through the
reference tables.  For a single, never-seen-before IDS expression it falls back
to the structure-preserving form and therefore misses equivalences such as

    ⿱十⿵冂并  →  ⿵𲓜并

where the top/bottom tree and the enclosure tree describe the same glyph.
This helper keeps the table projection as the first choice and then applies a
small, lossless rebracketing pass to expressions that are not in the table.
"""
from __future__ import annotations

from .parser import IDSComposite, IDSLeaf, parse_node


def _rebracket(top: IDSComposite) -> str | None:
    """Canonicalize ``⿱ A (⿵ B C)`` as ``⿵ (⿱ A B) C``.

    This is the common "top component above an enclosure" layout used by
    glyphs such as 南/𠀊 variants.  Only structural children are considered;
    leaf suffixes are preserved.
    """
    if top.operator != "⿱" or len(top.children) != 2:
        return None
    left, right = top.children
    if not isinstance(right, IDSComposite) or right.operator != "⿵" or len(right.children) != 2:
        return None
    inner_left, inner_right = right.children
    inner = "⿱" + _render(left) + _render(inner_left)
    from .levels import default_levels

    chars = default_levels().lookup(inner, 1)
    inner_text = chars[0] if len(chars) == 1 else inner
    return "⿵" + inner_text + _render(inner_right)


def _render(node) -> str:
    if isinstance(node, IDSLeaf):
        return node.char + node.suffix
    if isinstance(node, IDSComposite):
        out = node.operator + (f"[{node.bracket_param}]" if node.bracket_param else "")
        return out + "".join(_render(c) for c in node.children)
    return str(node)


def normalise_expression(expression: str) -> str:
    """Normalize one lv0-style IDS expression to its lv1 spelling.

    Table projection is attempted first; if the expression is unknown, the
    tree is compressed bottom-up and rebracketed when the top/enclosure shape
    is recognized.
    """
    text = (expression or "").strip()
    if not text:
        return text
    from .levels import default_levels

    levels = default_levels()
    conv = levels.convert_expression(text, 0, 1)
    if conv.provenance not in ("identity", "structural"):
        return conv.text.split(";")[0]

    node = parse_node(text)
    if node is None:
        return text

    def walk(n) -> str:
        if isinstance(n, IDSLeaf):
            return n.char + n.suffix
        if isinstance(n, IDSComposite):
            s = n.operator + (f"[{n.bracket_param}]" if n.bracket_param else "")
            s += "".join(walk(c) for c in n.children)
            rb = _rebracket(n)
            if rb:
                return rb
            chars = levels.lookup(s, 1)
            return chars[0] if len(chars) == 1 else s
        return str(n)

    return walk(node)
