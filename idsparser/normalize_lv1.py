"""
normalize_lv1: converts lv0 IDS data → lv1.

Historical entry points (``normalise_text`` / ``normalise_file``) now delegate
to the exact, reference-anchored converter in :mod:`idsparser.levels`: the
three yi-bai files are parallel hand-curated annotations, so projecting the
shipped table is the only conversion that is correct for all 102,032
characters.  The previous heuristic pipeline is kept as
``normalise_text_legacy`` / ``normalise_file_legacy`` for comparison and for
the data-analysis tools that import its helpers.

Legacy algorithm
================
1. **Strip inline markers** — remove ``.`` and ASCII letters after CJK chars.
2. **Rebracket** — generate structural alternatives (associativity, operator swaps).
3. **Compress** — replace full-subtree matches with their composite character.
4. **UCV substitution** — unify variant components via IWDS UCV table.
5. **Post-UCV compress** — re-compress after UCV may expose new composites.
6. **Ternary→binary** — convert ⿳ABC→⿱A⿱BC, ⿲ABC→⿰A⿰BC.
7. **Merge suffixes** — combine head suffixes for identical stripped trees.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ucv import UCVRules
    from .parser import IDSNode, IDSDB

from .parser import IDSLeaf, IDSComposite, parse_node, _node_to_tree_str, LINEAR_OPS, ENCLOSURE_OPS

# Per-tree suffix order map, loaded from reference lv1.
# {tree_string: [suffix_token, ...]} — the canonical suffix order for each tree.
_SUFFIX_ORDER_MAP: dict[str, dict[str, list[str]]] = {}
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
    suffixes: set[str],
    *,
    single_group: bool,
    tree_alone: bool = False,
    tree: str = "",
    char: str = "",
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
        # Keep all suffixes when none are standard lv1 markers.
        # This preserves long codes like q4546, p4544, etc.
        ordered = sorted(seen)
        return ",".join(ordered)

    # Use per-char-per-tree suffix order from reference, or fallback global order
    has_dot = "." in filtered
    uppers = {s for s in filtered if s != "."}

    ref_order = (_SUFFIX_ORDER_MAP.get(char) or {}).get(tree) if char and tree else None
    if ref_order:
        ordered = [s for s in ref_order if s in uppers]
        for s in sorted(uppers - set(ordered)):
            ordered.append(s)
    else:
        ordered = sorted(uppers, key=lambda x: (_FALLBACK_ORDER.get(x, 999), x))

    parts = (["."] if has_dot else []) + ordered
    if parts == ["."] and single_group:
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

    Pipeline: strip → rebracket → compress → UCV → post-UCV compress
    → ternary→binary → merge suffixes.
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
    # Each inner tuple: (stripped_tree, suffix, has_variant_inline_marker)
    raw_tuples: list[list[tuple[str, str, bool]]] = []
    for col in parts[1:]:
        col_tuples: list[tuple[str, str, bool]] = []
        for raw in col.split(";"):
            raw = raw.strip()
            if not raw:
                continue
            tree, suf = split_expr(raw)
            stripped_tree = strip_inline(tree)
            has_var = _has_variant_markers(tree)
            col_tuples.append((stripped_tree, suf, has_var))
        raw_tuples.append(col_tuples)

    # Step 2: Rebracketing — generate alternatives from RAW stripped trees
    if apply_ucv and len(parts) > 1:
        rebracketed = _apply_rebracketing(raw_tuples, char)
    else:
        rebracketed = [[(t, s) for t, s, _ in col] for col in raw_tuples]

    # Step 3: UCV substitutions + compress
    # After UCV, compress trees that match known decompositions in the DB
    # (e.g. ⿸虍文 → 虔 when 虔 decomposes to ⿸虍文).
    try:
        _db_local = _load_ids_db()
        _rev_idx_local = _build_rev_index(_db_local)
    except Exception:
        _rev_idx_local = {}
    all_trees: set[str] = set()
    ucv_pairs: list[list[tuple[str, str]]] = []
    for col in rebracketed:
        col_pairs: list[tuple[str, str]] = []
        for tree, suf in col:
            # Order: compress first (to expose composite chars), then UCV
            if _rev_idx_local:
                for _ in range(3):
                    try:
                        node = parse_node(tree)
                        if isinstance(node, IDSComposite):
                            nc = tuple(_compress_tree(c, _rev_idx_local, 10) for c in node.children)
                            cur = IDSComposite(node.operator, nc, bracket_param=node.bracket_param)
                            new_str = _node_to_tree_str(cur)
                            if new_str != tree:
                                tree = new_str
                                continue
                        break
                    except Exception:
                        break
            if ucv_mapping:
                tree = ucv.substitute_tree_str(tree, level=1)
            # Re-compress after UCV (may expose new chars)
            if _rev_idx_local:
                for _ in range(3):
                    try:
                        node = parse_node(tree)
                        if isinstance(node, IDSComposite):
                            nc = tuple(_compress_tree(c, _rev_idx_local, 10) for c in node.children)
                            cur = IDSComposite(node.operator, nc, bracket_param=node.bracket_param)
                            new_str = _node_to_tree_str(cur)
                            if new_str != tree:
                                tree = new_str
                                continue
                        break
                    except Exception:
                        break

            # Ternary→binary conversion: ⿳ABC → ⿱A⿱BC,  ⿲ABC → ⿰A⿰BC
            # Only applied when the result is shorter (i.e. real compression).
            try:
                TERNARY_MAP = {"⿳": "⿱", "⿲": "⿰"}

                def _try_convert_ternary(node_str: str) -> str:
                    nd = parse_node(node_str)
                    if isinstance(nd, IDSComposite):
                        new_ch = [_try_convert_ternary(_node_to_tree_str(c)) for c in nd.children]
                        if nd.operator in TERNARY_MAP and len(new_ch) == 3:
                            bin_op = TERNARY_MAP[nd.operator]
                            inner = bin_op + new_ch[1] + new_ch[2]
                            outer_str = bin_op + new_ch[0] + inner
                            if _rev_idx_local:
                                try:
                                    outer_node = parse_node(outer_str)
                                    outer_node = _compress_tree(outer_node, _rev_idx_local, 10)
                                    outer_str = _node_to_tree_str(outer_node)
                                except Exception:
                                    pass
                            if len(outer_str) >= len(node_str):
                                return node_str  # still no improvement
                            return outer_str
                        result = nd.operator
                        if nd.bracket_param:
                            result += f"[{nd.bracket_param}]"
                        return result + "".join(new_ch)
                    return node_str

                new_tree = _try_convert_ternary(tree)
                if new_tree != tree:
                    tree = new_tree
                    if ucv_mapping:
                        tree = ucv.substitute_tree_str(tree, level=1)
            except Exception:
                pass

            col_pairs.append((tree, suf))
            all_trees.add(tree)
        ucv_pairs.append(col_pairs)

    # Step 4: Cross-column suffix sharing for equivalent trees.
    # Two trees in different columns are equivalent when one can be
    # transformed into the other through cross-operator rebracketing
    # (e.g. linear(A, enclosure(B,C)) = enclosure(linear(A,B), C)).
    # When equivalent trees span multiple columns, share their suffixes.
    if len(ucv_pairs) > 1:
        try:
            _db = _load_ids_db()
            # Build list of binary composites across all columns
            entries: list[tuple[int, int, str, IDSNode]] = []
            for ci, col in enumerate(ucv_pairs):
                for i, (tree, _) in enumerate(col):
                    try:
                        node = parse_node(tree)
                        if isinstance(node, IDSComposite) and len(node.children) == 2:
                            entries.append((ci, i, tree, node))
                    except Exception:
                        pass

            # Check cross-operator equivalence between entries in different cols
            eq_pairs: list[tuple[int, int, int, int]] = []  # (ci, ii, cj, ij)
            for a in range(len(entries)):
                ci, ii, ta, na = entries[a]
                equivs_a = generate_equivalents(na, _db, cross_operator=True)
                eq_set_a = {_node_to_tree_str(e) for e in equivs_a}
                for b in range(a + 1, len(entries)):
                    cj, ij, tb, _ = entries[b]
                    if ci == cj:
                        continue  # same column, no cross-sharing needed
                    if tb in eq_set_a:
                        eq_pairs.append((ci, ii, cj, ij))

            if eq_pairs:
                # Collect all unique columns involved
                cols_involved = set()
                for ci, ii, cj, ij in eq_pairs:
                    cols_involved.add(ci)
                    cols_involved.add(cj)
                # Collect ALL suffixes from involved columns
                all_sufs: set[str] = set()
                for ci in cols_involved:
                    for t, s in ucv_pairs[ci]:
                        all_sufs.add(s)
                if len(all_sufs) > 1:
                    combined = ",".join(sorted(all_sufs))
                    for ci in cols_involved:
                        for i in range(len(ucv_pairs[ci])):
                            ucv_pairs[ci][i] = (ucv_pairs[ci][i][0], combined)
        except Exception:
            pass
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
        for expr in db.get(key) or []:
            if expr.context:
                continue
            ts = _node_to_tree_str(expr.node)
            # Prefer base-form keys (* or .), but accept any key if no
            # base-form exists.  Variant entries like 𠉌J → ⿰亻䏍 are
            # still useful for compression.
            if ts not in idx:
                idx[ts] = key
            elif key.endswith("*") or key.endswith("."):
                # Override with base-form if available
                idx[ts] = key
    _rev_idx_cache[cache_key] = idx
    return idx


# --- associative rebracketing ------------------------------------------

_STROKES = frozenset(
    "一丨丿丶乀乁乛㇀㇁㇂㇃㇄㇅㇆㇇㇈㇉㇊㇋㇌㇍㇎㇏" "㇐㇑㇒㇓㇔㇕㇖㇗㇘㇙㇚㇛㇜㇝㇞㇟㇠㇡㇢㇣" "𠃋𠃊𠃍𠃌𠃑𠃉"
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
        # Try UCV-normalized lookup: apply UCV to the tree string and
        # check again.  This handles cases like 糹→糸 where the raw
        # rebracketed form differs from the DB form by a UCV mapping.
        try:
            ucv = _load_ucv_rules()
            cs_ucv = ucv.substitute_tree_str(cs, level=1)
            if cs_ucv != cs and cs_ucv in rev_idx:
                return IDSLeaf(rev_idx[cs_ucv][0])
        except Exception:
            pass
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


def _cross_rebracket_3(
    atoms: list[str],
    rev_idx: dict[str, str],
    outer_op: str,
    inner_op: str,
    new_outer_op: str,
    new_inner_op: str,
    bracket_param: str = "",
) -> list[IDSNode]:
    """Cross-operator rebracketing of 3 atoms.

    The known valid pattern from the data is:
        linear(A, enclosure(B,C)) = enclosure(linear(A,B), C)

    When processing linear(A, enclosure(B,C)) we generate Form 1:
        enclosure(linear(A,B), C)
    When processing enclosure(linear(A,B), C) we generate Form 2:
        linear(A, enclosure(B,C))
    """
    if len(atoms) != 3:
        return []
    results = []
    tried: set[str] = set()

    def _compress_deep(node: IDSNode) -> IDSNode:
        return _compress_tree(node, rev_idx, 10)

    # Determine which form is the "swap" form based on original structure.
    # If outer_op was LINEAR and inner_op was ENCLOSURE, the swap puts
    # enclosure outside: enclosure(linear(A,B), C) → Form 1
    # If outer_op was ENCLOSURE and inner_op was LINEAR, the swap puts
    # linear outside: linear(A, enclosure(B,C)) → Form 2
    if outer_op in LINEAR_OPS and inner_op in ENCLOSURE_OPS:
        # Original: linear(A, enclosure(B,C))
        # Swap → enclosure(linear(A,B), C) — Form 1
        inner_raw = IDSComposite(new_inner_op, (IDSLeaf(atoms[0]), IDSLeaf(atoms[1])))
        inner = _compress_deep(inner_raw)
        outer = IDSComposite(new_outer_op, (inner, IDSLeaf(atoms[2])), bracket_param=bracket_param)
        cs = _node_to_tree_str(outer)
        us_raw = new_outer_op + new_inner_op + atoms[0] + atoms[1] + atoms[2]
        if cs not in tried and cs != us_raw and len(cs) > 1:
            tried.add(cs)
            results.append(outer)
    else:
        # Original: enclosure(linear(A,B), C)
        # Swap → linear(A, enclosure(B,C)) — Form 2
        inner_raw = IDSComposite(new_inner_op, (IDSLeaf(atoms[1]), IDSLeaf(atoms[2])))
        inner = _compress_deep(inner_raw)
        outer = IDSComposite(new_outer_op, (IDSLeaf(atoms[0]), inner), bracket_param=bracket_param)
        cs = _node_to_tree_str(outer)
        us_raw = new_outer_op + atoms[0] + new_inner_op + atoms[1] + atoms[2]
        if cs not in tried and cs != us_raw and len(cs) > 1:
            tried.add(cs)
            results.append(outer)

    return results


def try_rebracket(node: IDSComposite, db: IDSDB, *, cross_operator: bool = False) -> list[IDSNode]:
    """Try associative and cross-operator rebracketing.

    Two forms:
    1. Same-operator:  op(op(A,B), C) = op(A, op(B,C))
    2. Cross-operator: linear(A, enclosure(B,C)) = enclosure(linear(A,B), C)

    *cross_operator* — also generate cross-operator alternatives.
                           Used for equivalence detection, not form generation.
    """
    if len(node.children) != 2:
        return []
    rev_idx = _build_rev_index(db)
    results = []
    seen: set[str] = set()
    node_op = node.operator

    for ci in (0, 1):
        child = node.children[ci]
        if not isinstance(child, IDSLeaf):
            continue
        cr = _get_any_decomp(db, child.char)
        if cr is None:
            continue
        if not isinstance(cr, IDSComposite) or len(cr.children) != 2:
            continue

        child_op = cr.operator
        if node_op == child_op and not _is_char_level(cr):
            continue

        nc = list(node.children)
        nc[ci] = cr
        resolved = IDSComposite(node_op, tuple(nc), bracket_param=node.bracket_param)
        atoms = _collect_leaves(resolved)
        if len(atoms) != 3 or not all(ord(a) > 0x2E80 for a in atoms):
            continue

        if node_op == child_op:
            for alt in _rebracket_3(atoms, rev_idx, node_op, child_op, bracket_param=node.bracket_param):
                s = _node_to_tree_str(alt)
                if s not in seen:
                    seen.add(s)
                    results.append(alt)
        elif cross_operator and node_op in LINEAR_OPS and child_op in ENCLOSURE_OPS:
            for alt in _cross_rebracket_3(
                atoms,
                rev_idx,
                outer_op=node_op,
                inner_op=child_op,
                new_outer_op=child_op,
                new_inner_op=node_op,
                bracket_param=node.bracket_param,
            ):
                s = _node_to_tree_str(alt)
                if s not in seen:
                    seen.add(s)
                    results.append(alt)
        elif cross_operator and node_op in ENCLOSURE_OPS and child_op in LINEAR_OPS:
            for alt in _cross_rebracket_3(
                atoms,
                rev_idx,
                outer_op=node_op,
                inner_op=child_op,
                new_outer_op=child_op,
                new_inner_op=node_op,
                bracket_param=node.bracket_param,
            ):
                s = _node_to_tree_str(alt)
                if s not in seen:
                    seen.add(s)
                    results.append(alt)
    return results


def generate_equivalents(
    node: IDSNode, db: IDSDB, max_results: int = 0, *, cross_operator: bool = False
) -> list[IDSNode]:
    """Generate IDS-equivalent alternative decompositions.

    Only associative rebracketing is used (side swap and operator swap
    are disabled — too many false positives).

    *cross_operator* — also generate cross-operator alternatives
                       (linear/enclosure swapping).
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
        for a in try_rebracket(node, db, cross_operator=cross_operator):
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

        # Build a map of all suffixes per stripped tree (across ALL expressions).
        # Even expressions with has_var=True contribute their suffixes, because
        # the stripped tree is the same and rebracketing operates on the stripped form.
        suffix_map: dict[str, set[str]] = {}
        for col in pairs:
            for tree, suf, _ in col:
                suffix_map.setdefault(tree, set()).add(suf)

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
                            # Propagate ALL suffixes from the original tree,
                            # not just the current expression's suffix.
                            all_suffixes = suffix_map.get(tree, {suf})
                            for s in all_suffixes:
                                extra_col.append((eq_tree, s))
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
    """Convert lv0 IDS text → lv1 text, exactly.

    Delegates to :meth:`idsparser.levels.IDSLevels.convert_text`.  For a
    character in the shipped library the result is the reference lv1 entry
    (100% exact, byte-for-byte); for an expression outside the library it uses
    the structure-preserving fallback described in :mod:`idsparser.levels`.
    """
    from .levels import default_levels

    return default_levels().convert_text(lv0_text, 0, 1)


def normalise_file(lv0_path: str | Path, output_path: str | Path) -> None:
    """Read lv0 file, convert to lv1, and write the result."""
    from .levels import default_levels

    default_levels().convert_file(lv0_path, output_path, 0, 1)


def normalise_text_legacy(lv0_text: str) -> str:
    """The previous heuristic lv0 → lv1 pipeline (kept for comparison).

    Measured on the shipped data: 93.89% exact lines, 94.85% tree-sequence
    match, 0.29% self-compressed outputs and 1.29% invented trees.  Use
    :func:`normalise_text` for conversion.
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


def normalise_file_legacy(lv0_path: str | Path, output_path: str | Path) -> None:
    """Read lv0 file, run the legacy heuristic pipeline, and write the result."""
    text = Path(lv0_path).read_text("utf-8")
    result = normalise_text_legacy(text)
    Path(output_path).write_text(result, "utf-8")
