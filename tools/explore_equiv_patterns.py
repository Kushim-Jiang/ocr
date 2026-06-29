"""Analyze transformation patterns in IDS-equivalent expressions."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids, get_ids
from idsparser.normalize_lv1 import normalise_text, strip_inline, split_expr
from idsparser.parser import IDSLeaf, IDSComposite, IDSPrimitive, IDSRef, IDSBracket, IDSNode, IDSExpr, parse_node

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
    result = []
    if isinstance(node, IDSLeaf):
        result.append(node.char)
    elif isinstance(node, IDSComposite):
        for c in node.children:
            result.extend(collect_leaves(c))
    return result


def count_operators(tree_str: str) -> int:
    """Count IDC operators in a tree string."""
    return sum(1 for c in tree_str if c in "⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿲⿳⿾⿿")


def get_op(tree_str: str) -> str:
    """Get the root operator of a tree."""
    for c in tree_str:
        if c in "⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿲⿳⿾⿿":
            return c
    return ""


def main():
    lv0_text = (ROOT / "ids_lv0.txt").read_text("utf-8")
    lv1_ref_raw = (ROOT / "ids_lv1.txt").read_text("utf-8")
    lv1_comp = normalise_text(lv0_text)

    ref = parse_dict(lv1_ref_raw)
    comp = parse_dict(lv1_comp)
    db = load_ids(ROOT / "ids_lv0.txt")

    # Build reverse index: subtree string �?character key
    rev_idx = {}
    for key in db.keys():
        exprs = db.get(key)
        if exprs:
            for expr in exprs:
                ts = node_to_str(expr.node)
                rev_idx[ts] = key

    patterns = {
        "op_swap": 0,  # Same children, different operator
        "assoc_left": 0,  # �?A, �?B, C)) �?�?�?A, B), C)
        "assoc_right": 0,  # �?�?A, B), C) �?�?A, �?B, C))
        "swap_sides": 0,  # ⿰AB �?⿰BA (commutation)
        "wrap_change": 0,  # Different wrapping of the same sub-tree
        "complex": 0,  # Multiple changes
    }

    # Collect detailed samples
    samples_op_swap = []
    samples_assoc = []
    samples_swap = []

    for c in sorted(ref):
        r = ref.get(c, "")
        co = comp.get(c, "")
        if not r or not co:
            continue
        if r == co:
            continue

        try:
            # Collect computed trees
            comp_trees = {}
            for col in co.split("\t"):
                for e in col.split(";"):
                    e = e.strip()
                    if not e:
                        continue
                    t, suf = split_expr(e)
                    comp_trees[t] = suf

            # Collect ref trees
            ref_trees = {}
            for col in r.split("\t"):
                for e in col.split(";"):
                    e = e.strip()
                    if not e:
                        continue
                    t, suf = split_expr(e)
                    ref_trees[t] = suf

            # Find extra trees in ref
            for rt in ref_trees:
                if rt in comp_trees:
                    continue

                # Try to parse
                try:
                    rnode = parse_node(rt)
                    r_leaves = collect_leaves(rnode)
                    r_op = get_op(rt)

                    # Check each computed tree for equivalence
                    for ct in comp_trees:
                        try:
                            cnode = parse_node(ct)
                            c_leaves = collect_leaves(cnode)
                            c_op = get_op(ct)

                            if set(r_leaves) != set(c_leaves):
                                continue
                            if len(r_leaves) != len(c_leaves):
                                continue

                            # Same atoms - categorize
                            if len(r_leaves) == 2:
                                if r_op != c_op:
                                    patterns["op_swap"] += 1
                                    if len(samples_op_swap) < 15:
                                        samples_op_swap.append((c, ct, rt, c_op, r_op))
                                elif rt != ct:
                                    # Check if it's a side swap
                                    rn = parse_node(rt)
                                    cn = parse_node(ct)
                                    if isinstance(rn, IDSComposite) and isinstance(cn, IDSComposite):
                                        r_chars = [str(x) for x in rn.children]
                                        c_chars = [str(x) for x in cn.children]
                                        if len(r_chars) == 2 and len(c_chars) == 2:
                                            if r_chars == list(reversed(c_chars)):
                                                patterns["swap_sides"] += 1
                                                if len(samples_swap) < 10:
                                                    samples_swap.append((c, ct, rt))
                                            else:
                                                patterns["complex"] += 1
                            else:
                                # 3+ atoms - likely associativity change
                                patterns["assoc_left" if len(c_leaves) == len(r_leaves) else "complex"] += 1
                                if len(samples_assoc) < 15:
                                    samples_assoc.append((c, ct, rt, c_leaves, r_leaves))

                        except:
                            pass
                except:
                    pass
        except:
            pass

    total = sum(patterns.values())
    print(f"Total equivalent expression pairs: {total}")
    for k, v in patterns.items():
        print(f"  {k}: {v} ({v/total*100:.1f}%)" if total else f"  {k}: {v}")

    print()
    print("=== Operator swap samples (same 2 atoms, different IDC) ===")
    for c, ct, rt, cop, rop in samples_op_swap:
        print(f"  {c}: {ct} ({cop}) �?{rt} ({rop})")

    print()
    print("=== Associativity samples (3+ atoms, different bracketing) ===")
    for c, ct, rt, cl, rl in samples_assoc:
        print(f"  {c}: {ct} �?{rt}")
        print(f"    leaves: {cl} �?{rl}")

    print()
    print("=== Side swap samples (⿰AB �?⿰BA) ===")
    for c, ct, rt in samples_swap:
        print(f"  {c}: {ct} �?{rt}")


if __name__ == "__main__":
    main()
