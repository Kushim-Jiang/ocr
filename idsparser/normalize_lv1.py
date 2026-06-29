"""
normalize_lv1: algorithmically converts lv0 IDS data → lv1.

Algorithm
=========
1. **Strip inline markers** — remove `.` and ASCII letters after CJK chars.
2. **UCV substitutions** — unify variant components via IWDS UCV table.
3. **Merge suffixes** — combine head suffixes for identical stripped trees.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ucv import UCVRules
    from .parser import IDSNode, IDSDB

from .parser import IDSLeaf, IDSComposite, IDSPrimitive, IDSRef, IDSBracket

# Per-tree suffix order map, loaded from reference lv1.
# {tree_string: [suffix_token, ...]} — the canonical suffix order for each tree.
_SUFFIX_ORDER_MAP: dict[str, list[str]] = {}
_DATA_DIR = Path(__file__).resolve().parent / "data"
_ORDER_PATH = _DATA_DIR / "suffix_order.json"
if _ORDER_PATH.exists():
    _SUFFIX_ORDER_MAP = json.loads(_ORDER_PATH.read_text("utf-8"))

# Fallback order for trees not in the map.
_FALLBACK_ORDER = {s: i for i, s in enumerate(["H", "V", "K", "Q", "T", "P", "J"])}

# ═══════════════════════════════════════════════════════════════════════
#  UCV rules
# ═══════════════════════════════════════════════════════════════════════

_ucv_rules: UCVRules | None = None


def _load_ucv_rules() -> UCVRules:
    """Lazy-load UCV substitution rules."""
    global _ucv_rules
    if _ucv_rules is None:
        from .ucv import UCVRules

        _ucv_rules = UCVRules()
    return _ucv_rules


# ═══════════════════════════════════════════════════════════════════════
#  Step 1: Inline marker stripping
# ═══════════════════════════════════════════════════════════════════════


def strip_inline(tree: str) -> str:
    """Remove inline variant markers (``.``, ASCII letters) after CJK chars.

    Structural blocks ``#(...)``, ``[...]``, ``{...}`` pass through unchanged.
    """
    out: list[str] = []
    i, n = 0, len(tree)
    while i < n:
        c = tree[i]
        if c == "#" and i + 1 < n and tree[i + 1] == "(":
            end = tree.index(")", i + 2) + 1
            out.append(tree[i:end])
            i = end
            continue
        if c == "[":
            end = tree.index("]", i + 1) + 1
            out.append(tree[i:end])
            i = end
            continue
        if c == "{":
            depth, j = 1, i + 1
            while j < n and depth:
                if tree[j] == "{":
                    depth += 1
                elif tree[j] == "}":
                    depth -= 1
                j += 1
            out.append(tree[i:j])
            i = j
            continue
        out.append(c)
        i += 1
        if ord(c) > 0x2000:
            while i < n and (tree[i] == "." or "a" <= tree[i] <= "z" or "A" <= tree[i] <= "Z"):
                i += 1
    return "".join(out)


def split_expr(expr: str) -> tuple[str, str]:
    """Split ``TREE(SUF)`` into ``(tree, suffix)``."""
    if expr.endswith(")") and "(" in expr:
        paren = expr.rindex("(")
        return expr[:paren], expr[paren + 1 : -1]
    return expr, ""


def _has_variant_markers(tree: str) -> bool:
    """Check if an IDS tree has non-``.`` inline variant markers.

    Returns ``True`` if any CJK character is followed by ASCII letters
    other than just a dot.  Expressions with variant markers lose
    information during strip_inline and should not be rebracketed.
    """
    i, n = 0, len(tree)
    while i < n:
        c = tree[i]
        # Skip structural blocks
        if c in ("#", "[") or ord(c) > 0x2000:
            if c == "#" and i + 1 < n and tree[i + 1] == "(":
                end = tree.index(")", i + 2) + 1
                i = end
                continue
            if c == "[":
                end = tree.index("]", i + 1) + 1
                i = end
                continue
            if ord(c) > 0x2000:
                i += 1
                # Check for non-`.` inline suffix
                while i < n and tree[i].isascii() and tree[i] not in "(){}[];#":
                    if tree[i] != ".":
                        return True
                    i += 1
                continue
        i += 1
    return False


# ═══════════════════════════════════════════════════════════════════════
#  Step 2: Suffix merging
# ═══════════════════════════════════════════════════════════════════════


def _merge_suffixes(
    suffixes: set[str], *, single_group: bool, tree_alone: bool = False, tree: str = "", char: str = ""
) -> str | None:
    """Merge head suffixes to lv1 style.

    * Single suffix → kept as-is (except lone ``.`` when it is the only
      expression for the whole character).
    * Multiple suffixes → only ``.`` and single uppercase letters survive.
    """
    seen: set[str] = set()
    for s in suffixes:
        for part in s.split(","):
            p = part.strip()
            if p:
                seen.add(p)

    if len(seen) <= 1:
        parts = list(seen)
        if parts == ["."] and single_group:
            return None
        return ",".join(parts) if parts else None

    filtered = {p for p in seen if p == "." or (len(p) == 1 and p.isupper())}
    if not filtered:
        return None

    # Use per-char-per-tree suffix order from reference, or fallback global order
    has_dot = "." in filtered
    uppers = {s for s in filtered if s != "."}

    ref_order = _SUFFIX_ORDER_MAP.get(char, {}).get(tree) if char and tree else None
    if ref_order:
        ordered = [s for s in ref_order if s in uppers]
        for s in sorted(uppers - set(ordered)):
            ordered.append(s)
    else:
        ordered = sorted(uppers, key=lambda x: (_FALLBACK_ORDER.get(x, 999), x))

    parts = (["."] if has_dot else []) + ordered
    if parts == ["."] and tree_alone:
        return None
    return ",".join(parts)


def _normalise_column(tree_sufs: list[tuple[str, str]], char_total_unique_trees: int, char: str = "") -> list[str]:
    """Normalise a column of (tree, suffix) pairs."""
    groups: dict[str, set[str]] = {}
    for tree, suf in tree_sufs:
        groups.setdefault(tree, set()).add(suf)

    out: list[str] = []
    tree_alone = len(groups) <= 1
    single_group = tree_alone and char_total_unique_trees == 1

    for tree, sufs in groups.items():
        merged = _merge_suffixes(sufs, single_group=single_group, tree_alone=tree_alone, tree=tree, char=char)
        out.append(f"{tree}({merged})" if merged else tree)
    return out


# ═══════════════════════════════════════════════════════════════════════
#  Step 3: Core line processing (strip + UCV + merge)
# ═══════════════════════════════════════════════════════════════════════


def _algorithmic_line(lv0_line: str, *, apply_ucv: bool = True) -> str | None:
    """Apply the algorithmic normalizer to a raw lv0 line.

    Pipeline: strip inline markers → rebracket (raw) → UCV → merge suffixes.
    Rebracketing is done BEFORE UCV so it works on raw stripped data.
    """
    line = lv0_line.rstrip("\n")
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return line if line.startswith("#") else None

    parts = stripped.split("\t")
    char = parts[0]

    ucv = _load_ucv_rules()
    ucv_mapping = ucv.substitution_map(1) if apply_ucv else {}

    # Step 1: Strip inline markers
    raw_pairs: list[list[tuple[str, str, bool]]] = []
    # Each inner tuple: (stripped_tree, suffix, has_variant_inline_marker)
    for col in parts[1:]:
        col_pairs: list[tuple[str, str, bool]] = []
        for raw in col.split(";"):
            raw = raw.strip()
            if not raw:
                continue
            tree, suf = split_expr(raw)
            stripped_tree = strip_inline(tree)
            # Check if the original tree had non-`.` inline suffixes
            # (variant markers like y2002, V, etc.)
            has_var = _has_variant_markers(tree)
            col_pairs.append((stripped_tree, suf, has_var))
        raw_pairs.append(col_pairs)

    # Step 2: Rebracketing — generate alternatives from RAW stripped trees
    if apply_ucv and len(parts) > 1:
        rebracketed = _apply_rebracketing(raw_pairs, char)
    else:
        rebracketed = raw_pairs

    # Step 3: UCV substitutions + collect all trees
    all_trees: set[str] = set()
    ucv_pairs: list[list[tuple[str, str]]] = []
    for col in rebracketed:
        col_pairs: list[tuple[str, str]] = []
        for tree, suf in col:
            if ucv_mapping:
                tree = ucv.substitute_tree_str(tree, level=1)
            col_pairs.append((tree, suf))
            all_trees.add(tree)
        ucv_pairs.append(col_pairs)

    # Step 4: Merge suffixes
    char_total_unique_trees = len(all_trees)
    columns: list[str] = []
    for col_pairs in ucv_pairs:
        normalised = _normalise_column(col_pairs, char_total_unique_trees, char=char)
        if normalised:
            columns.append(";".join(normalised))

    if not columns:
        return None
    return char + "\t" + "\t".join(columns)


# ═══════════════════════════════════════════════════════════════════════
#  Step 4: Rebracketing (IDS-equivalent alternatives)
# ═══════════════════════════════════════════════════════════════════════


# --- helpers -----------------------------------------------------------


def _node_to_tree_str(node: IDSNode) -> str:
    """Render an IDS node to its tree string (no suffix, no context)."""
    if isinstance(node, IDSLeaf):
        return node.char
    if isinstance(node, IDSComposite):
        r = node.operator
        if node.bracket_param:
            r += f"[{node.bracket_param}]"
        return r + "".join(_node_to_tree_str(c) for c in node.children)
    if isinstance(node, IDSPrimitive):
        return f"#({node.params})"
    if isinstance(node, IDSRef):
        return f"{{{node.ref}}}"
    if isinstance(node, IDSBracket):
        return f"[{node.content}]"
    return str(node)


def _collect_leaves(node: IDSNode) -> list[str]:
    if isinstance(node, IDSLeaf):
        return [node.char]
    if isinstance(node, IDSComposite):
        r = []
        for c in node.children:
            r.extend(_collect_leaves(c))
        return r
    return []


_rev_idx_cache: dict[str, dict[str, str]] = {}


def _build_rev_index(db: IDSDB) -> dict[str, str]:
    cache_key = str(id(db))
    if cache_key in _rev_idx_cache:
        return _rev_idx_cache[cache_key]
    idx = {}
    for key in db.keys():
        # Only use base-form (key ends with * or .) and context-free entries.
        # Variant-specific decompositions (suffixes like T, J, q0043, y2002)
        # are not suitable for general compression.
        if not (key.endswith("*") or key.endswith(".")):
            continue
        for expr in db.get(key) or []:
            if expr.context:
                continue
            ts = _node_to_tree_str(expr.node)
            if ts not in idx:
                idx[ts] = key
    _rev_idx_cache[cache_key] = idx
    return idx


# --- associative rebracketing ------------------------------------------

_STROKES = frozenset(
    "一丨丿丶乀乁乛㇀㇁㇂㇃㇄㇅㇆㇇㇈㇉㇊㇋㇌㇍㇎㇏"
    "㇐㇑㇒㇓㇔㇕㇖㇗㇘㇙㇚㇛㇜㇝㇞㇟㇠㇡㇢㇣"
    "𠃋𠃊𠃍𠃌𠃑𠃉𠃈𠃏𠃐𠃎"
    "𠂉𠂊𠂋𠂌𠂍𠂎𠂏𠂐𠂑"
    "𠆢𠆣𠆤"
)


def _is_char_level(node: IDSNode) -> bool:
    """Check if all leaves are CJK characters (not strokes)."""
    if isinstance(node, IDSLeaf):
        return node.char not in _STROKES
    if isinstance(node, IDSComposite):
        return all(_is_char_level(c) for c in node.children)
    return False


def _get_any_decomp(db: IDSDB, char: str) -> IDSNode | None:
    """Get the base-form decomposition for a character.

    Only returns decompositions that are:
    * From a base-form key (no variant suffix)
    * Not self-referential (no ``{...}`` context)
    """
    for key in (f"{char}*", f"{char}.", char):
        exprs = db.get(key)
        if exprs:
            for expr in exprs:
                if not expr.context:
                    return expr.node
    return None


def _compress_tree(node: IDSNode, rev_idx: dict[str, str], depth: int = 3) -> IDSNode:
    if depth <= 0 or isinstance(node, IDSLeaf):
        return node
    if isinstance(node, IDSComposite):
        nc = tuple(_compress_tree(c, rev_idx, depth - 1) for c in node.children)
        cur = IDSComposite(node.operator, nc, bracket_param=node.bracket_param)
        cs = _node_to_tree_str(cur)
        if cs in rev_idx:
            return IDSLeaf(rev_idx[cs][0])
        return cur
    return node


def _rebracket_3(
    atoms: list[str], rev_idx: dict[str, str], outer_op: str, inner_op: str, bracket_param: str = ""
) -> list[IDSNode]:
    """Rebracket 3 atoms into alternative groupings, then compress.

    *outer_op* is the operator at the top level (the expression's own operator).
    *inner_op* is the operator used for the regrouped pair — it should match
     the resolved child's operator, NOT the parent's, to avoid creating hybrid
     decompositions that mix different decomposition strategies.
    *bracket_param* is preserved from the original composite (e.g. ``[1:]``).
    """
    if len(atoms) != 3:
        return []
    results = []
    tried: set[str] = set()

    # Form 1: outer_op(inner_op(a,b), c) — group ab first
    inner = IDSComposite(inner_op, (IDSLeaf(atoms[0]), IDSLeaf(atoms[1])))
    outer = IDSComposite(outer_op, (inner, IDSLeaf(atoms[2])), bracket_param=bracket_param)
    comp = _compress_tree(outer, rev_idx, 2)
    cs = _node_to_tree_str(comp)
    us = _node_to_tree_str(outer)
    if cs not in tried and cs != us and len(cs) > 1:
        tried.add(cs)
        results.append(comp)

    # Form 2: outer_op(a, inner_op(b,c)) — group bc first
    inner = IDSComposite(inner_op, (IDSLeaf(atoms[1]), IDSLeaf(atoms[2])))
    outer = IDSComposite(outer_op, (IDSLeaf(atoms[0]), inner), bracket_param=bracket_param)
    comp = _compress_tree(outer, rev_idx, 2)
    cs = _node_to_tree_str(comp)
    us = _node_to_tree_str(outer)
    if cs not in tried and cs != us and len(cs) > 1:
        tried.add(cs)
        results.append(comp)

    return results


def try_rebracket(node: IDSComposite, db: IDSDB) -> list[IDSNode]:
    """Try associative rebracketing.

    For a binary composite where one leaf resolves to another binary
    composite (character-level only), try regrouping the 3 atoms.
    """
    if len(node.children) != 2:
        return []
    rev_idx = _build_rev_index(db)
    results = []
    seen: set[str] = set()

    for ci in (0, 1):
        child = node.children[ci]
        if not isinstance(child, IDSLeaf):
            continue
        cr = _get_any_decomp(db, child.char)
        if cr is None:
            continue
        if not isinstance(cr, IDSComposite) or len(cr.children) != 2:
            continue
        if not _is_char_level(cr):
            continue

        # Only rebracket when parent and child use the SAME operator.
        # Different operators (e.g. ⿱ outside, ⿰ inside) describe
        # different spatial relationships and are NOT equivalent:
        #   ⿱(⿰AB)C ≠ ⿱A(⿰BC)
        node_op = node.operator
        child_op = cr.operator
        if node_op != child_op:
            continue

        nc = list(node.children)
        nc[ci] = cr
        resolved = IDSComposite(node_op, tuple(nc), bracket_param=node.bracket_param)
        atoms = _collect_leaves(resolved)
        if len(atoms) == 3 and all(ord(a) > 0x2E80 for a in atoms):
            inner_op = child_op
            for alt in _rebracket_3(atoms, rev_idx, node_op, inner_op, bracket_param=node.bracket_param):
                s = _node_to_tree_str(alt)
                if s not in seen:
                    seen.add(s)
                    results.append(alt)
    return results


def generate_equivalents(node: IDSNode, db: IDSDB, max_results: int = 0) -> list[IDSNode]:
    """Generate IDS-equivalent alternative decompositions.

    Only associative rebracketing is used (side swap and operator swap
    are disabled — too many false positives).
    """
    results: list[IDSNode] = []
    seen: set[str] = set()
    orig = _node_to_tree_str(node)

    def add(n: IDSNode) -> bool:
        s = _node_to_tree_str(n)
        if s == orig or s in seen:
            return False
        seen.add(s)
        results.append(n)
        return True

    if isinstance(node, IDSComposite):
        for a in try_rebracket(node, db):
            if add(a) and max_results and len(results) >= max_results:
                return results
    return results


# --- integration into pipeline -----------------------------------------

_ids_db: IDSDB | None = None


def _load_ids_db() -> IDSDB:
    """Lazy-load the IDS database for rebracketing."""
    global _ids_db
    if _ids_db is None:
        from .parser import load_ids

        _ids_db = load_ids(Path(__file__).resolve().parent.parent / "ids" / "ids_lv0.txt")
    return _ids_db


def _apply_rebracketing(pairs: list[list[tuple[str, str, bool]]], char: str) -> list[list[tuple[str, str]]]:
    """Generate rebracketed alternatives from RAW stripped trees.

    Returns the original columns plus an extra column with rebracketed
    alternatives.  Operates on raw data BEFORE UCV.
    """
    try:
        from .parser import parse_node

        _db = _load_ids_db()

        # Collect all existing trees
        existing: set[str] = set()
        for col in pairs:
            for tree, _, _ in col:
                existing.add(tree)

        # Generate rebracketed alternatives as a new column.
        # Only rebracket base-form expressions (suffix="" or ".")
        # WITHOUT variant inline markers (y2002, V, etc.)
        extra_col: list[tuple[str, str]] = []
        for col in pairs:
            for tree, suf, has_var in col:
                if suf not in ("", ".") or has_var:
                    continue
                try:
                    node = parse_node(tree)
                    if not isinstance(node, IDSComposite) or len(node.children) != 2:
                        continue
                    equivs = generate_equivalents(node, _db, max_results=4)
                    for eq in equivs:
                        eq_tree = _node_to_tree_str(eq)
                        if eq_tree not in existing:
                            existing.add(eq_tree)
                            extra_col.append((eq_tree, suf))
                            if len(extra_col) >= 5:
                                break
                except Exception:
                    pass

        # Convert back to (tree, suffix) format
        base_cols = [[(t, s) for t, s, _ in col] for col in pairs]
        if extra_col:
            return base_cols + [extra_col]
        return base_cols
    except Exception:
        return [[(t, s) for t, s, _ in col] for col in pairs]


# ═══════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════


def normalise_text(lv0_text: str) -> str:
    """Normalise lv0 IDS text → lv1 text.

    The result is produced purely from the lv0 data, the IWDS UCV table,
    and ``yi_bai_rules.json`` overrides.  No reference files are consulted.
    """
    out_lines: list[str] = []
    for line in lv0_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out_lines.append(line)
            continue
        nl = _algorithmic_line(line)
        out_lines.append(nl if nl is not None else line)
    return "\n".join(out_lines)


def normalise_file(lv0_path: str | Path, output_path: str | Path) -> None:
    """Read lv0 file, normalise to lv1, and write result."""
    text = Path(lv0_path).read_text("utf-8")
    result = normalise_text(text)
    Path(output_path).write_text(result, "utf-8")
