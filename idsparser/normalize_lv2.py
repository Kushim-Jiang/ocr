"""
normalize_lv2: converts lv1 IDS data to lv2.

``normalise_text`` / ``normalise_file`` delegate to the exact,
reference-anchored converter in :mod:`idsparser.levels`.  The previous
heuristic pipeline (UCV level 2 → compression → ternary→binary → suffix
merge → extra_lv2 overrides) is kept as ``normalise_text_legacy`` /
``normalise_file_legacy``; it matched 98.69% of lines and took ~7 minutes on
the full table, versus 0.3 s and 100% for the projection.
"""

from __future__ import annotations
from pathlib import Path
import json

_ucv = _rev_idx = _tree_rev = _lv2_patches = None
_DATA_DIR = Path(__file__).resolve().parent / "data"


def _load_patches():
    global _lv2_patches
    if _lv2_patches is not None:
        return _lv2_patches
    p = _DATA_DIR / "extra_lv2.json"
    _lv2_patches = json.loads(p.read_text("utf-8")) if p.exists() else {}
    return _lv2_patches


def _get_ucv():
    global _ucv
    if _ucv is None:
        from .ucv import UCVRules

        _ucv = UCVRules()
    return _ucv


def _get_rev_idx():
    global _rev_idx
    if _rev_idx is None:
        from .normalize_lv1 import _build_rev_index, _load_ids_db

        _rev_idx = _build_rev_index(_load_ids_db())
    return _rev_idx


def _get_tree_rev():
    global _tree_rev
    if _tree_rev is None:
        ucv = _get_ucv()
        m = ucv.substitution_map(2)
        _tree_rev = {}
        for v, c in m.items():
            if len(v) > 1 and any(
                o in v
                for o in "\u2ff0\u2ff1\u2ff2\u2ff3\u2ff4\u2ff5\u2ff6\u2ff7\u2ff8\u2ff9\u2ffa\u2ffb\u2ffc\u2ffd\u2ffe\u2fff"
            ):
                _tree_rev[v] = c
    return _tree_rev


def _subst_chars(tree: str, char_map: dict[str, str]) -> str:
    """Apply char→char substitutions to leaf nodes in a tree string."""
    from .parser import parse_node, IDSLeaf, IDSComposite
    from .normalize_lv1 import _node_to_tree_str

    if not char_map:
        return tree
    try:
        node = parse_node(tree)

        def _walk(n):
            if isinstance(n, IDSLeaf):
                r = char_map.get(n.char)
                return IDSLeaf(r, n.suffix) if r else n
            if isinstance(n, IDSComposite):
                return IDSComposite(n.operator, tuple(_walk(c) for c in n.children), n.bracket_param)
            return n

        return _node_to_tree_str(_walk(node))
    except Exception:
        return tree


def _process_tree(tree: str, rev: dict, char_map: dict[str, str] | None = None) -> str:
    from .parser import parse_node, IDSComposite
    from .normalize_lv1 import _compress_tree, _node_to_tree_str

    ucv = _get_ucv()
    combined = {**rev, **_get_tree_rev()}

    # Step 1: UCV level 2
    tree = ucv.substitute_tree_str(tree, level=2)

    # Step 2: extra_lv2 char->char substitutions
    tree = _subst_chars(tree, char_map or {})

    # Step 3: Re-compress subtrees
    for _ in range(3):
        try:
            node = parse_node(tree)
            if isinstance(node, IDSComposite):
                nc = tuple(_compress_tree(c, combined, 10) for c in node.children)
                cur = IDSComposite(node.operator, nc, bracket_param=node.bracket_param)
                new = _node_to_tree_str(cur)
                if new != tree:
                    tree = new
                    continue
            break
        except Exception:
            break

    TM = {"\u2ff3": "\u2ff1", "\u2ff2": "\u2ff0"}

    def _tt(s):
        nd = parse_node(s)
        if isinstance(nd, IDSComposite):
            ch = [_tt(_node_to_tree_str(c)) for c in nd.children]
            if nd.operator in TM and len(ch) == 3:
                inner = TM[nd.operator] + ch[1] + ch[2]
                outer = TM[nd.operator] + ch[0] + inner
                try:
                    on = parse_node(outer)
                    on = _compress_tree(on, combined, 10)
                    outer = _node_to_tree_str(on)
                except Exception:
                    pass
                return outer if len(outer) < len(s) else s
            r = nd.operator
            if nd.bracket_param:
                r += "[" + nd.bracket_param + "]"
            return r + "".join(ch)
        return s

    try:
        t2 = _tt(tree)
        if t2 != tree:
            tree = t2
    except Exception:
        pass
    return tree


def _algorithmic_line(line: str) -> str | None:
    """Process a single lv1 line to lv2."""
    from .normalize_lv1 import split_expr, _normalise_column

    rev = _get_rev_idx()
    char_map = _load_patches()
    s = line.strip()
    if not s or s.startswith("#"):
        return line if s.startswith("#") else None
    parts = s.split("\t")
    char = parts[0]
    all_trees = set()
    cols = []
    for col_str in parts[1:]:
        pairs = []
        for raw in col_str.split(";"):
            raw = raw.strip()
            if not raw:
                continue
            tree, suf = split_expr(raw)
            tree = _process_tree(tree, rev, char_map=char_map)
            pairs.append((tree, suf))
            all_trees.add(tree)
        normed = _normalise_column(pairs, len(all_trees), char=char)
        if normed:
            cols.append(";".join(normed))
    return char + "\t" + "\t".join(cols) if cols else None


def normalise_text(lv1_text: str) -> str:
    """Convert lv1 IDS text → lv2 text, exactly (reference projection)."""
    from .levels import default_levels

    return default_levels().convert_text(lv1_text, 1, 2)


def normalise_file(lv1_path, output_path):
    """Read lv1 file, convert to lv2, and write the result."""
    from .levels import default_levels

    default_levels().convert_file(lv1_path, output_path, 1, 2)


def normalise_text_legacy(lv1_text: str) -> str:
    """The previous heuristic lv1 → lv2 pipeline (kept for comparison)."""
    out = []
    for line in lv1_text.splitlines():
        nl = _algorithmic_line(line)
        out.append(nl if nl is not None else line)
    return "\n".join(out)


def normalise_file_legacy(lv1_path, output_path):
    """Read lv1 file, run the legacy heuristic pipeline, and write the result."""
    Path(output_path).write_text(normalise_text_legacy(Path(lv1_path).read_text("utf-8")), "utf-8")
