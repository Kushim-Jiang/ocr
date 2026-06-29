# IDS Parser

A parser for [yi-bai/ids](https://github.com/yi-bai/ids) — Ideographic Description Sequences with MIT license.

## Quick Start

```python
from idsparser import load_ids, get_ids

# Load the database
db = load_ids("ids/ids_lv0.txt")
# → IDSDB(156702 entries)

# Look up a character
get_ids(db, "亣")
# → {'亣.': ['⿱丶.丌*'], '亣J': ['⿱丶s丌*']}

# Look up a specific variant
get_ids(db, "亣.")
# → {'亣.': ['⿱丶.丌*']}

# Look up the base form (no suffix → *)
get_ids(db, "井")
# → {'井*': ['⿻廾.一.']}
```

## Data Model

All node types are **hashable** `frozen dataclass`:

| Type | Meaning | Example |
|---|---|---|
| `IDSLeaf('丶', '.')` | Character + suffix | `丶.` |
| `IDSLeaf('丌', '')` | Character, base form | `丌*` |
| `IDSComposite('⿱', (a, b))` | IDC operator + children | `⿱丶.丌*` |
| `IDSPrimitive('H')` | Primitive shape | `#(H)` |
| `IDSRef('一')` | Self/variant reference | `{一}` |
| `IDSBracket('1:')` | Bracket parameter | `[1:]` |
| `IDSExpr(node, suffix, context)` | Full expression | `{一}#(T)(t)` |

## Recursive Resolution

Resolve a character all the way down to primitive strokes:

```python
# 亣. = ⿱丶.丌*
#   → 丶.  = #(D)   (primitive dot)
#   → 丌*  = ⿹丅丿
#     → 丅 = ⿱一.丨
#       → 一. = #(H) (horizontal)
#       → 丨  = #(S) (vertical)
#     → 丿  = #(P)   (left-falling)
# Final: ⿱#(D)⿹⿱#(H)#(S)#(P)

trees = db.resolve("亣.")
for t in trees:
    print(t)
# → ⿱#(D)⿹⿱#(H)#(S)#(P)
```

## Working with AST Nodes

```python
from idsparser import load_ids, get_ids
from idsparser.parser import IDSLeaf, IDSComposite

db = load_ids("ids/ids_lv0.txt")

expr = get_ids(db, "井*")["井*"][0]  # IDSExpr
root = expr.node                     # IDSComposite('⿻', ...)

# Walk the tree
def collect_leaves(node):
    if isinstance(node, IDSLeaf):
        return [str(node)]
    if isinstance(node, IDSComposite):
        result = []
        for child in node.children:
            result.extend(collect_leaves(child))
        return result
    return [str(node)]

collect_leaves(root)
# → ['廾.', '一.']
```

## Loading Other Levels

```python
db_lv1 = load_ids("ids/ids_lv1.txt")
db_lv2 = load_ids("ids/ids_lv2.txt")
```
