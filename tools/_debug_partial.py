"""Debug partial resolution cache."""

import sys

sys.path.insert(0, ".")
from idsparser.parser import load_ids, _node_to_tree_str, IDSLeaf, IDSComposite, IDSPrimitive

db = load_ids("ids/ids_lv0.txt")


def to_partial(node):
    if isinstance(node, IDSLeaf):
        for tree in db.resolve(node.char + "."):
            resolved = _node_to_tree_str(tree)
            if resolved.startswith("#"):
                return IDSPrimitive(resolved[2:-1])
        return node
    if isinstance(node, IDSComposite):
        kids = [to_partial(c) for c in node.children]
        if all(a is b for a, b in zip(kids, node.children)):
            return node
        return IDSComposite(node.operator, node.bracket_param, kids)
    return node


# Check 勺
for k in db._data:
    if k.startswith("勺"):
        print(f"Key: {k}")
        for e in db._data[k]:
            raw = _node_to_tree_str(e.node)
            partial = _node_to_tree_str(to_partial(e.node))
            sep = "$"
            print(f"  Raw:     {raw}")
            print(f"  Partial: {partial}")
            target = "⿹勹#(D)".replace("#(D)", "#(D)")
            print(f"  Target:  ⿹勹#(D)")
            print(f"  Match:   {partial == '⿹勹#(D)'}")
