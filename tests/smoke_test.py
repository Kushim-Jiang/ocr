"""Quick smoke test — run from repo root:  python -m tests.smoke_test"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser import load_ids, get_ids
from idsparser.parser import IDSLeaf, IDSComposite, IDSExpr, IDSBracket, IDSNode

db = load_ids(Path(__file__).resolve().parent.parent / "ids" / "ids_lv0.txt")
print(f"Loaded {len(db)} entries")

tests = ["乣", "井", "亣", "一", "三", "丈", "东", "丗", "丝", "丑", "与", "亚"]
for test in tests:
    result = get_ids(db, test)
    items = "; ".join(f"{k}: {[str(e) for e in v]}" for k, v in result.items())
    print(f"{test} => {{{items}}}")

print()
print("Specific lookups:")
print(f'  亣. => {get_ids(db, "亣.")}')
print(f'  井* => {get_ids(db, "井*")}')
print(f'  一t => {get_ids(db, "一t")}')
print(f'  一. => {get_ids(db, "一.")}')

# Test structure and hashability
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
# Hashable
s: set[IDSLeaf | IDSExpr] = {leaf1, leaf2, expr}
print(f"  Hashable: set size = {len(s)}")

# Test specific complex expressions
print()
print("Complex tree:")
# 与. = ⿹⿺㇉*一.一.
result = get_ids(db, "与")
print(f"  与. = {result.get('与.', ['?'])[0]}")

# Test node types
print()
expr = get_ids(db, "一.")["一."][0]
print(f"  一. node type: {type(expr.node).__name__} => {expr.node}")
expr = get_ids(db, "一t")["一t"][0]
print(f"  一t node type: {type(expr.node).__name__}, context={expr.context!r} => {expr}")
expr = get_ids(db, "东*")["东*"][0]
print(f"  东* has bracket: {expr}")


# Check if it has IDSBracket inside
def find_bracket(node: IDSNode) -> IDSBracket | None:
    if isinstance(node, IDSBracket):
        return node
    if isinstance(node, IDSComposite):
        for c in node.children:
            r = find_bracket(c)
            if r:
                return r
    return None


b = find_bracket(expr.node)
print(f"  东* bracket node: {b}")
