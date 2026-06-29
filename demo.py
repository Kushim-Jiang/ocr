"""Usage demo for idsparser.

Run with:  python demo.py
"""

from idsparser import load_ids, get_ids
from idsparser.normalize_lv1 import normalise_text
from idsparser.parser import IDSLeaf, IDSComposite, IDSPrimitive, IDSNode

# ── 1. Load the database ───────────────────────────────────────────────
db = load_ids("ids/ids_lv0.txt")
print(f"Loaded {len(db)} entries\n")

# ── 2. Look up a character ────────────────────────────────────────────
result = get_ids(db, "亣")
print("=== get_ids('亣') ===")
for key, exprs in result.items():
    for e in exprs:
        print(f"  {key} = {e}")
# Output:
#   亣. = ⿱丶.丌*
#   亣J = ⿱丶s丌*

# ── 3. Look up a specific variant ─────────────────────────────────────
result = get_ids(db, "井*")  # * = base form (no suffix)
print("\n=== 井* (base form) ===")
for e in result.get("井*", []):
    print(f"  {e}")
# Output: ⿻廾.一.

# ── 4. Multiple decompositions (tab- or ;-separated) ──────────────────
result = get_ids(db, "三")
print("\n=== 三 (two decompositions) ===")
for e in result.get("三*", []):
    print(f"  {e}")
# Output: ⿱一.二.   and   ⿱二.一.

result = get_ids(db, "丈")
print("\n=== 丈 (three variants) ===")
for key, exprs in result.items():
    for e in exprs:
        print(f"  {key} = {e}")
# Output:
#   丈. = ⿻𠂇.乀.
#   丈K = ⿻𠂇.乀t
#   丈d = ⿻𠂇.丶.

# ── 5. Recursively resolve down to primitive strokes ──────────────────
trees = db.resolve("亣.")
print("\n=== db.resolve('亣.') ===")
for t in trees:
    print(f"  {t}")
# Output: ⿱#(D)⿹⿱#(H)#(S)#(P)

# ── 6. Work with AST nodes directly ───────────────────────────────────
print("\n=== AST traversal ===")

expr = get_ids(db, "亣.")["亣."][0]
root = expr.node  # IDSComposite('⿱', ...)


def describe(node: IDSNode, indent: int = 0) -> None:
    prefix = "  " * indent
    if isinstance(node, IDSLeaf):
        print(f"{prefix}LEAF {node}")
    elif isinstance(node, IDSPrimitive):
        print(f"{prefix}PRIM {node}")
    elif isinstance(node, IDSComposite):
        print(f"{prefix}{node.operator}")
        for child in node.children:
            describe(child, indent + 1)


describe(root)

# Output:
#   ⿱
#     LEAF 丶.
#     ⿹
#       ⿱
#         LEAF 一.
#         LEAF 丨
#       LEAF 丿

# ── 7. Normalize lv0 → lv1 / lv2 ─────────────────────────────────────
print("\n=== Normalizer (lv0 → lv1) ===")
sample = "七\t⿻乚.一.(.);⿻乚w一.(T);⿻乚t一.(t)\n"
print(f"  lv0: {sample.strip()}")
print(f"  lv1: {normalise_text(sample).strip()}")

sample2 = "丄\t⿱丨一(.);⿱丨一t(t)\n"
print(f"\n  lv0: {sample2.strip()}")
print(f"  lv1: {normalise_text(sample2).strip()}")

# ── 8. Use context metadata ({...} prefix) ────────────────────────────
expr = get_ids(db, "一t")["一t"][0]
print("\n=== Context info ===")
print(f"  expr     = {expr}")
print(f"  node     = {expr.node}")
print(f"  suffix   = {expr.suffix!r}")
print(f"  context  = {expr.context!r}")
print(f"  to_full  = {expr.to_full()}")
