"""部分 resolve — 遇到 top-1000 lv0 部件就停止继续分解。

完整 resolve 会把所有叶子压到笔画 (#(...))；
部分 resolve 在叶子是"常用部件"(char+suffix ∈ top-1000) 时保留该部件，
让模型在部件层面输出，缩短序列、增强语义。
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

from idsparser.parser import IDSLeaf, IDSComposite, IDSPrimitive, IDSRef, IDSBracket


def load_top_components(path: str | Path = "data/top1000_components.txt") -> set[str]:
    """加载 top-1000 部件单位集合 (如 口.、木d、艹H).

    The list is a build artifact produced by ``python -m tools.count_components``
    (``data/`` is git-ignored, so it must be regenerated on a fresh clone).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — regenerate it with: python -m tools.count_components"
        )
    comps: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        unit = line.split("\t")[0]
        comps.add(unit)
    return comps


def leaf_unit(node: IDSLeaf) -> str:
    """部件单位 = 字符 + 后缀。无后缀为 '*'."""
    return node.char + (node.suffix if node.suffix else "*")


def render_with_suffix(node) -> str:
    """渲染树，叶子保留后缀 (口.、木d)。base 叶子渲染为 char*."""
    if isinstance(node, IDSLeaf):
        return node.char + (node.suffix if node.suffix else "*")
    if isinstance(node, IDSComposite):
        r = node.operator
        if node.bracket_param:
            r += f"[{node.bracket_param}]"
        return r + "".join(render_with_suffix(c) for c in node.children)
    if isinstance(node, IDSPrimitive):
        return f"#({node.params})"
    if isinstance(node, IDSRef):
        return f"{{{node.ref}}}"
    if isinstance(node, IDSBracket):
        return f"[{node.content}]"
    return str(node)


def resolve_partial(
    node,
    db,
    components: set[str],
    depth: int = 200,
    visiting: frozenset = frozenset(),
    max_variants: int = 256,
):
    """递归部分 resolve：叶子若是常用部件则保留，否则继续分解到笔画.

    ``max_variants`` bounds the combinatorial explosion of ``product`` over
    children — without it a char whose components each have several
    decompositions can blow up exponentially.
    """
    if depth <= 0:
        return [node]

    if isinstance(node, IDSLeaf):
        unit = leaf_unit(node)
        # 常用部件 → 保留，不继续分解
        if unit in components:
            return [node]
        leaf_key = unit
        if leaf_key in db._data and leaf_key not in visiting:
            new_visiting = visiting | {leaf_key}
            results: list = []
            for expr in db._data[leaf_key]:
                results.extend(resolve_partial(expr.node, db, components, depth - 1, new_visiting, max_variants))
            return results[:max_variants] if results else [node]
        return [node]

    if isinstance(node, IDSComposite):
        resolved_children = [
            resolve_partial(c, db, components, depth - 1, visiting, max_variants) for c in node.children
        ]
        combined: list = []
        for combo in product(*resolved_children):
            combined.append(IDSComposite(node.operator, combo, node.bracket_param))
            if len(combined) >= max_variants:
                break
        return combined

    # IDSPrimitive, IDSRef, IDSBracket → 终止
    return [node]


def partial_resolve_key(db, key: str, components: set[str]) -> list[str]:
    """对 DB key 做部分 resolve，返回渲染后的字符串列表（去空白）."""
    exprs = db.get(key)
    if not exprs:
        return []
    results: list[str] = []
    seen: set[str] = set()
    for expr in exprs:
        for tree in resolve_partial(expr.node, db, components):
            s = render_with_suffix(tree).replace(" ", "").replace("\t", "")
            if s not in seen:
                seen.add(s)
                results.append(s)
    return results
