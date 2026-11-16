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

| Type                             | Meaning                 | Example       |
| -------------------------------- | ----------------------- | ------------- |
| `IDSLeaf('丶', '.')`             | Character + suffix      | `丶.`         |
| `IDSLeaf('丌', '')`              | Character, base form    | `丌*`         |
| `IDSComposite('⿱', (a, b))`     | IDC operator + children | `⿱丶.丌*`    |
| `IDSPrimitive('H')`              | Primitive shape         | `#(H)`        |
| `IDSRef('一')`                   | Self/variant reference  | `{一}`        |
| `IDSBracket('1:')`               | Bracket parameter       | `[1:]`        |
| `IDSExpr(node, suffix, context)` | Full expression         | `{一}#(T)(t)` |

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

---

# IDS OCR — image generation and model training

Render IDS (Ideographic Description Sequences) into 128×128 grayscale images and
train an end-to-end OCR model on them.

The task is **image → IDS string**, not image → character. A model that emits an
IDS can describe a glyph with no code point; a classifier can only name one that
has one. The reports under [`docs/`](docs/) measure what that difference costs
and buys.

## Data generation

```bash
# 100k label rows, text only (fast)
python generate.py --count 100000 --labels-only

# Labels plus rendered images
python generate.py --count 1000 --render --font serif

# Render images for existing labels
python generate.py --render --labels data/train/labels.jsonl
```

Generated rows (`data/train/labels.jsonl`):

```json
{ "file": "syn_000000.png", "ids": "⿰⿱#(-丿丶)⿻...", "composed": "⿰月木" }
```

- `composed` — the composed IDS (a glyph with no code point)
- `ids` — the full lv0 IDS resolved down to strokes (the training label)

### Composition strategy

1. **IDC frequency weighting** — operators are drawn at their frequency in the
   real lv0 database:

   ```
   ⿰ 55%  ⿱ 25%  ⿸ 6%  ⿺ 3%  ⿳ 3%  ⿴ 1%  ⿵ 1%  ⿲ 1%  ⿹ 1% …
   ```

2. **Positional frequency weighting** — each part is drawn at the probability it
   occupies that slot in real data:
   - ⿰ left: 氵 5% / 口 4% / 木 4% / 扌 4% …
   - ⿱ top: 艹 18% / 𥫗 7% / 穴 4% / 雨 3% …
   - ⿸ surround: 疒 25% / 广 15% / 厂 6% / 尸 5% …

3. **Learned layout** — part placement is learned from 78,922 samples in the
   GlyphWiki dump.

## Rendering

Two backends:

### 1. kage-engine + GlyphWiki outlines (high quality, recommended)

Loads Bézier data from `temp/dump/dump_newest_only.txt` and renders through
kage-engine.

```python
from ids2img.renderer import IDSRenderer

r = IDSRenderer(glyphwiki_dump="temp/dump/dump_newest_only.txt", font_cls=Serif)
img = r.render_ids("⿰日月", image_size=128)
img.save("output.png")
```

Two type styles:

| Style | Class | Notes |
| ----- | ----- | ----- |
| **Mincho (Japanese serif)** | `Serif` | with 鱗 uroko serifs; thin horizontals, thick verticals |
| **Gothic (Japanese sans)** | `Sans` | uniform straight strokes, plain |

### 2. Abstract stroke rendering (composed glyphs with no code point)

```python
from tools.generate_training_data import render_ids_tree

img = render_ids_tree("⿰#(H)#(S)", 128)
```

## Training

```python
# From scratch
python train.py --data-root data/train --epochs 100

# Continue from a checkpoint
python train.py --data-root data/train_v2 \
    --resume checkpoints/ids_ocr_baseline_best.pt \
    --epochs 50 --lr 1e-4
```

### Architecture

| Component | Structure                                           |
| --------- | --------------------------------------------------- |
| Encoder   | ViT (patch_size=8, embed_dim=256, depth=6, heads=8) |
| Decoder   | Transformer (depth=6, heads=8, causal LM)           |
| Input     | 128×128 grayscale                                   |
| Output    | lv0 IDS token sequence                              |

The vocabulary is 235 tokens: 16 IDC operators, 40 stroke primitives (`#(H)`,
`#(S)`, …), 55 stroke-chain and bracket parameters, 120 part characters, and 4
specials. That alphabet is closed, so a glyph that is not a character can still
be written.

### Incremental training

Each checkpoint holds weights, optimizer state and config, so `--resume` can
continue a run or start a new one on new data:

```bash
# First stage
python train.py --data-root data/batch1 --epochs 100

# Second stage (new data)
python train.py --data-root data/batch2 \
    --resume checkpoints/ids_ocr_baseline_best.pt \
    --epochs 50 --lr 1e-4
```

For the generative trainer behind the current models, see
[`tools/train_gen.py`](tools/train_gen.py) and the run scripts under `tools/`.

## Judging a checkpoint

Three checks are needed before comparing a result with anyone else's, because
"image → IDS accuracy" means different things in different output dialects. Each
has a tool, so the check is a command rather than a habit:

| Question | Tool |
| -------- | ---- |
| Does the holdout appear in training at all? | [`tools/exposure_audit.py`](tools/exposure_audit.py) — prints `exposure` and `writability` per character inventory |
| What fraction of the holdout can the declared output scope even express? | [`tools/scope_coverage.py`](tools/scope_coverage.py) — depth histogram, flat-structure share, share of labels writable with character leaves only |
| Does the model read the *arrangement*, or only the set of parts? | [`tools/structure_readout.py`](tools/structure_readout.py) — exchanges the two halves of a `⿰`/`⿱` glyph and reports `orig` / `swap` / `keeps` |

Equivalence between two IDS strings is decided by
[`tools/structure.py`](tools/structure.py): every character is expanded through
all dictionary paths, siblings under one axis re-associate (`⿰木⿰日月` =
`⿲木日月`), and the result is a total function rather than a bounded search.

```bash
.venv\Scripts\python.exe -m tools.exposure_audit --train-labels data_codecharts/labels.jsonl
.venv\Scripts\python.exe -m tools.scope_coverage --labels data_codecharts/labels_extj.jsonl
.venv\Scripts\python.exe -m tools.structure_readout --ckpt temp/gen/res192_best.pt --n 200
.venv\Scripts\python.exe -m pytest tests -q
```

## Project layout

```
ocr/
├── generate.py           # data generation entry point
├── tools/                # training, evaluation and audit scripts
│   ├── train_gen.py      #   generative trainer (current models)
│   ├── grammar_decode.py #   grammar-constrained beam search
│   ├── structure.py      #   deterministic IDS normal form (equivalence)
│   ├── exposure_audit.py #   holdout exposure / writability check
│   ├── scope_coverage.py #   declared-scope coverage on a label file
│   └── structure_readout.py  # counterfactual arrangement test
├── ids2img/              # IDS → image
│   ├── layout.py         #   learned layout engine
│   ├── renderer.py       #   kage-engine integration
│   ├── glyphwiki.py      #   GlyphWiki data loading
│   └── engine.py         #   high-level interface
├── model/                # OCR model
│   ├── model.py          #   ViT + Transformer
│   ├── tokenizer.py      #   IDS tokenizer
│   ├── dataset.py        #   data loading
│   └── train.py          #   training loop
├── idsparser/            # IDS parsing library
├── docs/                 # reports and measurements
├── temp/
│   ├── dump/             #   GlyphWiki outline data
│   ├── kage-engine-dev/  #   kage-engine, Python port
│   └── idskage-master/   #   IDS → Kage format
└── ids/                  # IDS databases
```
