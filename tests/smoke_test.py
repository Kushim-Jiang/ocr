"""Quick smoke test — run from repo root:  python -m tests.smoke_test"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

pytestmark = pytest.mark.skip(reason="Run directly via python -m tests.smoke_test")

from idsparser import load_ids, get_ids  # noqa: E402
from idsparser.parser import (  # noqa: E402
    IDSDB,
    IDSLeaf,
    IDSComposite,
    IDSExpr,
    IDSBracket,
    IDSNode,
    IDSPrimitive,
    IDSRef,
    parse_node,
)


def print_ids_tree(tree_str: str) -> None:
    """Parse an IDS tree string and print its structure."""
    node = parse_node(tree_str)

    def _walk(n: IDSNode, indent: int = 0) -> None:
        prefix = "  " * indent
        if isinstance(n, IDSLeaf):
            print(f"{prefix}LEAF {n.char}({n.suffix})" if n.suffix else f"{prefix}LEAF {n.char}")
        elif isinstance(n, IDSComposite):
            bp = f" [{n.bracket_param}]" if n.bracket_param else ""
            print(f"{prefix}{n.operator}{bp}")
            for c in n.children:
                _walk(c, indent + 1)
        elif isinstance(n, IDSPrimitive):
            print(f"{prefix}PRIM #({n.params})")
        elif isinstance(n, IDSRef):
            print(f"{prefix}REF {{{n.ref}}}")
        elif isinstance(n, IDSBracket):
            print(f"{prefix}BRACKET [{n.content}]")

    _walk(node)


def find_bracket(node: IDSNode) -> IDSBracket | None:
    if isinstance(node, IDSBracket):
        return node
    if isinstance(node, IDSComposite):
        for c in node.children:
            r = find_bracket(c)
            if r:
                return r
    return None


def test_load() -> IDSDB:
    db = load_ids(Path(__file__).resolve().parent.parent / "ids" / "ids_lv0.txt")
    print(f"Loaded {len(db)} entries")
    return db


def test_lookup(db) -> None:
    tests = ["乣", "井", "亣", "一", "三", "丈", "东", "丗", "丝", "丑", "与", "亚"]
    for test in tests:
        result = get_ids(db, test)
        items = "; ".join(f"{k}: {[str(e) for e in v]}" for k, v in result.items())
        print(f"{test} => {{{items}}}")


def test_specific_lookups(db) -> None:
    print()
    print("Specific lookups:")
    print(f'  亣. => {get_ids(db, "亣.")}')
    print(f'  井* => {get_ids(db, "井*")}')
    print(f'  一t => {get_ids(db, "一t")}')
    print(f'  一. => {get_ids(db, "一.")}')


def test_structure() -> None:
    print()
    print("IDSNode structure test:")
    leaf1 = IDSLeaf("廾", ".")
    leaf2 = IDSLeaf("一", ".")
    comp = IDSComposite("⿻", (leaf1, leaf2))
    expr = IDSExpr(comp)
    print(f"  str(expr): {expr}")
    print(f"  leaf1: {leaf1}")
    print(f"  expr.to_full(): {expr.to_full()}")
    print(f"  Repr: {expr!r}")
    s: set[IDSLeaf | IDSExpr] = {leaf1, leaf2, expr}
    print(f"  Hashable: set size = {len(s)}")


def test_complex(db) -> None:
    print()
    print("Complex tree:")
    result = get_ids(db, "与")
    print(f"  与. = {result.get('与.', ['?'])[0]}")

    print()
    expr = get_ids(db, "一.")["一."][0]
    print(f"  一. node type: {type(expr.node).__name__} => {expr.node}")
    expr = get_ids(db, "一t")["一t"][0]
    print(f"  一t node type: {type(expr.node).__name__}, context={expr.context!r} => {expr}")
    expr = get_ids(db, "东*")["东*"][0]
    print(f"  东* has bracket: {expr}")
    b = find_bracket(expr.node)
    print(f"  东* bracket node: {b}")

    print()
    print("print_ids_tree demo:")
    print_ids_tree("⿻[1:]亅⿱#(丿𠃊)八")


if __name__ == "__main__":
    db = test_load()
    # 乐 的所有 IDS 分解
    for key, exprs in get_ids(db, "乐").items():
        print(f"=== 乐{key[1:] if len(key) > 1 else ''} ===")
        for e in exprs:
            print_ids_tree(str(e.node))
            print()
