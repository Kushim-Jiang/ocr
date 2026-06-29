"""Explore IDS equivalence patterns - how atoms are rebracketed."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids, get_ids
from idsparser.normalize_lv1 import normalise_text, strip_inline, split_expr
from idsparser.parser import (
    IDSLeaf,
    IDSComposite,
    IDSPrimitive,
    IDSRef,
    IDSBracket,
    IDSNode,
    IDSExpr,
    parse_node,
    _Parser,
    IDC_ARITY,
)

ROOT = Path(__file__).resolve().parent.parent / "ids"


def parse_dict(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        out[parts[0]] = "\t".join(parts[1:]) if len(parts) > 1 else ""
    return out


def node_to_str(node: IDSNode) -> str:
    if isinstance(node, IDSLeaf):
        return node.char
    if isinstance(node, IDSComposite):
        result = node.operator
        if node.bracket_param:
            result += f"[{node.bracket_param}]"
        return result + "".join(node_to_str(c) for c in node.children)
    if isinstance(node, IDSPrimitive):
        return f"#({node.params})"
    if isinstance(node, IDSRef):
        return f"{{{node.ref}}}"
    if isinstance(node, IDSBracket):
        return f"[{node.content}]"
    return str(node)


def collect_leaves(node: IDSNode) -> list[str]:
    """Collect leaf characters in order."""
    result = []
    if isinstance(node, IDSLeaf):
        result.append(node.char)
    elif isinstance(node, IDSComposite):
        for c in node.children:
            result.extend(collect_leaves(c))
    return result


def resolve_one_level(db, node: IDSNode) -> IDSNode:
    """Resolve leaf nodes one level down using the DB."""
    if isinstance(node, IDSLeaf):
        key = node.char + (node.suffix if node.suffix else "*")
        exprs = db.get(key)
        if exprs:
            return exprs[0].node  # Use first decomposition
        return node
    if isinstance(node, IDSComposite):
        new_children = tuple(resolve_one_level(db, c) for c in node.children)
        return IDSComposite(node.operator, new_children, bracket_param=node.bracket_param)
    return node


def make_leaf(chars: str) -> IDSNode:
    """Create a leaf or composite from char(s)."""
    if len(chars) == 1:
        return IDSLeaf(chars)
    return IDSLeaf(chars[0])  # shouldn't happen


def build_index(db):
    """Build reverse index: tree_str -> character key."""
    idx = {}
    for key in db.keys():
        exprs = db.get(key)
        if exprs:
            tree_str = node_to_str(exprs[0].node)
            if tree_str not in idx:
                idx[tree_str] = []
            idx[tree_str].append(key)
    return idx


def main():
    lv0_text = (ROOT / "ids_lv0.txt").read_text("utf-8")
    lv1_ref_raw = (ROOT / "ids_lv1.txt").read_text("utf-8")
    lv1_comp = normalise_text(lv0_text)
    db = load_ids(ROOT / "ids_lv0.txt")

    ref = parse_dict(lv1_ref_raw)
    comp = parse_dict(lv1_comp)
    lv0 = parse_dict(lv0_text)

    # Build reverse index for sub-tree matching
    rev_idx = build_index(db)

    # Look at specific interesting cases
    cases = ["„ë?, "°•¶", "∞¢ä", "ß≤è", "„ñ?, "„ë?, "„ì?, "„ó?, "„ó?, "Ëì?, "°ââ"]

    print("=== One-level resolution and atom analysis ===\n")
    for c in cases:
        l0 = lv0.get(c, "")
        r = ref.get(c, "")
        co = comp.get(c, "")
        print(f"{c}:")
        print(f"  lv0: {l0}")
        print(f"  alg: {co}")
        print(f"  ref: {r}")

        # Parse each computed expression and resolve one level
        for col_idx, col in enumerate(co.split("\t") if co else []):
            for e_idx, e in enumerate(col.split(";") if col else []):
                e = e.strip()
                if not e:
                    continue
                tree_s, suf = split_expr(e)
                try:
                    node = parse_node(tree_s)
                    leaves = collect_leaves(node)
                    resolved = resolve_one_level(db, node)
                    resolved_str = node_to_str(resolved)
                    r_leaves = collect_leaves(resolved)
                    print(f"  expr {col_idx}.{e_idx}: {tree_s}")
                    print(f"    leaves: {leaves}")
                    print(f"    resolved: {resolved_str}")
                    print(f"    leaves (resolved): {r_leaves}")
                except Exception as ex:
                    print(f"    ERROR: {ex}")

        # Check ref expressions that are NOT in algorithm output
        if r and co:
            ref_trees = set()
            for col in r.split("\t"):
                for e in col.split(";"):
                    e = e.strip()
                    if not e:
                        continue
                    t, _ = split_expr(e)
                    ref_trees.add(t)
            comp_trees = set()
            for col in co.split("\t"):
                for e in col.split(";"):
                    e = e.strip()
                    if not e:
                        continue
                    t, _ = split_expr(e)
                    comp_trees.add(t)
            extra = ref_trees - comp_trees
            if extra:
                print(f"  EXTRA in ref: {extra}")
                for et in extra:
                    try:
                        enode = parse_node(et)
                        eleaves = collect_leaves(enode)
                        print(f"    {et} leaves: {eleaves}")
                    except:
                        pass
        print()

    # Now check: how many of the novel expressions have the same atoms
    # as some computed expression?
    print("=" * 60)
    print("Atom-set equivalence analysis")
    print("=" * 60)

    equiv_count = 0
    for c in sorted(ref):
        r = ref.get(c, "")
        co = comp.get(c, "")
        if not r or not co:
            continue
        if r == co:
            continue

        try:
            # Get atom sets from computed
            comp_atom_sets = []
            for col in co.split("\t"):
                for e in col.split(";"):
                    e = e.strip()
                    if not e:
                        continue
                    t, _ = split_expr(e)
                    node = parse_node(t)
                    comp_atom_sets.append(frozenset(collect_leaves(node)))

            # Get atom sets from ref, check for equivalence
            for col in r.split("\t"):
                for e in col.split(";"):
                    e = e.strip()
                    if not e:
                        continue
                    t, _ = split_expr(e)
                    try:
                        rnode = parse_node(t)
                        ratoms = frozenset(collect_leaves(rnode))
                        # Check if these atoms match any computed set
                        for catoms in comp_atom_sets:
                            if ratoms == catoms and catoms:
                                equiv_count += 1
                                break
                    except:
                        pass
        except:
            pass

    print(f"Novel ref expressions with atom-set equivalence: {equiv_count}")


if __name__ == "__main__":
    main()
