"""Build compact UCV-based substitution maps from lv0 + reference lv1/lv2.

Usage
    python tools/build_ucv_rules.py

Output
    idsparser/data/ucv_canonical.json  â€?{level: {variant: canonical}}

The maps are derived from the IWDS UCV groups (idsparser/data/iwds.xml).
For each group, the canonical form is the member that the reference uses
most often when the source tree contains any member of that group.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import IDSComposite, IDSLeaf, IDSNode, parse_node
from idsparser.ucv import parse_ucv, UCVGroup

ROOT = Path(__file__).resolve().parent.parent / "ids"
DATA = Path(__file__).resolve().parent.parent / "idsparser" / "data"


def _split_expr(expr: str) -> tuple[str, str]:
    """Split ``TREE(SUF)`` into ``(tree, suffix)``."""
    if expr.endswith(")") and "(" in expr:
        paren = expr.rindex("(")
        return expr[:paren], expr[paren + 1 : -1]
    return expr, ""


def _node_to_str(node: IDSNode) -> str:
    """Render an IDS node to its tree string (no suffix, no context)."""
    if isinstance(node, IDSLeaf):
        return node.char
    if isinstance(node, IDSComposite):
        result = node.operator
        if node.bracket_param:
            result += f"[{node.bracket_param}]"
        return result + "".join(_node_to_str(c) for c in node.children)
    return str(node)


def _parse_tree(text: str) -> IDSNode | None:
    """Parse just the tree part of an expression (no suffix)."""
    text = text.strip()
    if not text:
        return None
    try:
        return parse_node(text)
    except Exception:
        return None


def _tree_equal(a: IDSNode, b: IDSNode) -> bool:
    """Check whether two IDS trees are structurally identical."""
    if type(a) is not type(b):
        return False
    if isinstance(a, IDSLeaf):
        return a.char == b.char and a.suffix == b.suffix
    if isinstance(a, IDSComposite):
        return (
            a.operator == b.operator
            and a.bracket_param == b.bracket_param
            and len(a.children) == len(b.children)
            and all(_tree_equal(ca, cb) for ca, cb in zip(a.children, b.children))
        )
    return str(a) == str(b)


def _build_reverse_index(groups: list[UCVGroup]) -> dict[int, dict[str, UCVGroup]]:
    """Map each concrete component string to its UCV group."""
    rev: dict[int, dict[str, UCVGroup]] = {1: {}, 2: {}}
    for group in groups:
        if group.kind != "unifiable" or group.level not in (1, 2):
            continue
        for comp in group.components:
            rev[group.level][comp] = group
    return rev


def _apply_substitutions(node: IDSNode, mapping: dict[str, str]) -> IDSNode:
    """Recursively apply a variantâ†’canonical map to an IDS tree."""
    if isinstance(node, IDSLeaf):
        replacement = mapping.get(node.char)
        if replacement is not None:
            if len(replacement) == 1:
                return IDSLeaf(replacement, node.suffix)
            try:
                return parse_node(replacement)
            except Exception:
                return IDSLeaf(replacement, node.suffix)
        return node
    if isinstance(node, IDSComposite):
        new_children = tuple(_apply_substitutions(c, mapping) for c in node.children)
        return IDSComposite(node.operator, new_children, bracket_param=node.bracket_param)
    return node


def _find_single_substitution(
    algo_node: IDSNode,
    ref_node: IDSNode,
    rev: dict[str, UCVGroup],
) -> tuple[str, str] | None:
    """Return (variant, canonical) if ref follows from algo by one UCV swap."""
    algo_str = _node_to_str(algo_node)
    ref_str = _node_to_str(ref_node)

    if isinstance(algo_node, IDSLeaf):
        group = rev.get(algo_str)
        if group and ref_str in group.components:
            return (algo_str, ref_str)
        return None

    if isinstance(algo_node, IDSComposite) and isinstance(ref_node, IDSComposite):
        if algo_node.operator != ref_node.operator:
            return None
        if len(algo_node.children) != len(ref_node.children):
            return None
        diff_idx: int | None = None
        diff_pair: tuple[IDSNode, IDSNode] | None = None
        for idx, (ac, rc) in enumerate(zip(algo_node.children, ref_node.children)):
            if not _tree_equal(ac, rc):
                if diff_idx is not None:
                    return None  # more than one differing child
                diff_idx = idx
                diff_pair = (ac, rc)
        if diff_pair is not None:
            return _find_single_substitution(diff_pair[0], diff_pair[1], rev)

    return None


def _collect_votes(
    groups: list[UCVGroup],
    source_text: str,
    ref_text: str,
    level: int,
    mapping: dict[str, str],
) -> dict[UCVGroup, dict[str, int]]:
    """Collect per-group votes for canonical forms.

    For every UCV component that appears in the source tree, we record
    which member of the same group appears at the same position in the
    reference tree.  Both exact matches and single-substitution
    mismatches contribute votes.
    """
    rev = _build_reverse_index(groups)
    group_votes: dict[UCVGroup, dict[str, int]] = {}

    def add_vote(group: UCVGroup | None, component: str) -> None:
        if group is None or component not in group.components:
            return
        group_votes.setdefault(group, {})
        group_votes[group][component] = group_votes[group].get(component, 0) + 1

    def collect_equal(node: IDSNode) -> None:
        s = _node_to_str(node)
        if isinstance(node, IDSLeaf):
            add_vote(rev[level].get(s), s)
        if isinstance(node, IDSComposite):
            for child in node.children:
                collect_equal(child)

    for src_line, ref_line in zip(source_text.splitlines(), ref_text.splitlines()):
        src_stripped = src_line.strip()
        if not src_stripped or src_stripped.startswith("#"):
            continue

        src_parts = src_stripped.split("\t")
        ref_parts = ref_line.strip().split("\t")
        if len(src_parts) != len(ref_parts):
            continue

        for src_col, ref_col in zip(src_parts[1:], ref_parts[1:]):
            src_exprs = [e.strip() for e in src_col.split(";") if e.strip()]
            ref_exprs = [e.strip() for e in ref_col.split(";") if e.strip()]

            src_nodes: dict[str, IDSNode] = {}
            for e in src_exprs:
                tree_str, _ = _split_expr(e)
                node = _parse_tree(tree_str)
                if node is not None:
                    node = _apply_substitutions(node, mapping)
                    src_nodes[_node_to_str(node)] = node

            for ref_e in ref_exprs:
                ref_tree_str, _ = _split_expr(ref_e)
                ref_node = _parse_tree(ref_tree_str)
                if ref_node is None:
                    continue
                ref_key = _node_to_str(ref_node)

                if ref_key in src_nodes:
                    # Exact match after current substitutions â€?every UCV
                    # component in the tree votes for itself.
                    collect_equal(ref_node)
                    continue

                # Otherwise, look for a single UCV substitution that would
                # make one source tree equal to the reference tree.
                for src_node in src_nodes.values():
                    subst = _find_single_substitution(src_node, ref_node, rev[level])
                    if subst:
                        variant, canonical = subst
                        group = rev[level].get(variant)
                        if group is not None:
                            add_vote(group, canonical)

    return group_votes


def _infer_level(
    groups: list[UCVGroup],
    source_text: str,
    ref_text: str,
    level: int,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Infer a variantâ†’canonical map for a single UCV level.

    *source_text* is the input text for this level (lv0 for level 1,
    computed lv1 for level 2).

    Returns ``(mapping, meta)`` where *meta* records the UCV entry id for
    each variant: ``{variant: {"canonical": ..., "ucv": ...}}``.
    """
    mapping: dict[str, str] = {}
    meta: dict[str, dict[str, str]] = {}

    for iteration in range(5):  # iterative refinement
        group_votes = _collect_votes(groups, source_text, ref_text, level, mapping)

        new_mappings = 0
        for group, candidates in group_votes.items():
            if not candidates:
                continue
            canonical = max(candidates, key=lambda k: candidates[k])
            for variant in group.components:
                if variant != canonical and mapping.get(variant) != canonical:
                    mapping[variant] = canonical
                    meta[variant] = {"canonical": canonical, "ucv": group.entry_id}
                    new_mappings += 1

        print(f"  iteration {iteration + 1}: added/updated {new_mappings} mappings")
        if new_mappings == 0:
            break

    return mapping, meta


def _algorithmic_text(text: str) -> str:
    """Generate the current algorithmic output for every line."""
    from idsparser.normalize_lv1 import _algorithmic_line

    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out.append(line)
            continue
        algo = _algorithmic_line(line, apply_ucv=False)
        out.append(algo if algo is not None else line)
    return "\n".join(out)


def main() -> None:
    groups = parse_ucv()
    lv0_text = (ROOT / "ids_lv0.txt").read_text("utf-8")
    lv1_text = (ROOT / "ids_lv1.txt").read_text("utf-8")

    print("Generating algorithmic lv1 output (no UCV)...")
    algo_lv1_text = _algorithmic_text(lv0_text)

    print("Inferring lv1 UCV canonical forms...")
    lv1_map, lv1_meta = _infer_level(groups, algo_lv1_text, lv1_text, level=1)
    print(f"Inferred {len(lv1_map)} lv1 substitutions")

    # For lv2, the source is the computed lv1 text.
    from idsparser.normalize_lv1 import normalise_text

    lv1_computed = normalise_text(lv0_text)
    lv2_text = (ROOT / "ids_lv2.txt").read_text("utf-8")

    print("Inferring lv2 UCV canonical forms...")
    lv2_map, lv2_meta = _infer_level(groups, lv1_computed, lv2_text, level=2)
    print(f"Inferred {len(lv2_map)} lv2 substitutions")

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "ucv_canonical.json").write_text(
        json.dumps(
            {"1": lv1_meta, "2": lv2_meta},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "utf-8",
    )

    # Project-specific overrides that are not part of the IWDS UCV table
    # live in a separate file so they can be maintained by hand.
    yi_bai_path = DATA / "yi_bai_rules.json"
    if not yi_bai_path.exists():
        yi_bai_path.write_text('{"1":{},"2":{}}', "utf-8")


if __name__ == "__main__":
    main()
