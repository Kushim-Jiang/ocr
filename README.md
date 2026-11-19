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

## Converting Between Levels

The three files are parallel hand-curated annotations, not three outputs of one
rewrite system (lv1 adds paths lv0 lacks, drops others, and occasionally
re-arranges a tree). Use the shipped table instead of re-deriving it:

```python
from idsparser.levels import IDSLevels

levels = IDSLevels()
levels.convert_char("丘", 1, 0).columns   # exact lv0 entry
levels.convert_expression("⿰木d对", 0, 1).text   # '⿰木对'

# whole table, either direction — byte-exact
levels.convert_file("ids/ids_lv0.txt", "temp/lv1.txt", 0, 1)
```

Why a rule-based derivation tops out at 94.2% (lv0→lv1) / 98.6% (lv1→lv2),
and what the converter guarantees for expressions outside the library:
[`docs/2026-11-18-ids-levels-report.md`](docs/2026-11-18-ids-levels-report.md).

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

### Current result

The current best checkpoint is `temp/gen/vitnest2_best.pt` (25 M: ImageNet-21k
ViT-S/16 encoder, 3×256 decoder, **380-token vocabulary**, trained with multi-level
counterfactual compositions). On the full 4,405-row Ext J holdout, with the same
equivalence table used for every external comparison (`tools/eval_vs.py`, beam 4):

| system | `vs_char` | `vs_ids` | zero-shot |
| ------ | --: | --: | --- |
| **this repo, `vitnest2_best`** | **0.9344** | **0.8883** | yes |
| GlyphStudio 0.1.0, IDS branch | 0.9646 | 0.7432 | unknown (third party; no training list in the package) |
| GlyphStudio 0.1.0, unicode head | 0.9982 | 0.9734 | no (closed 101,997-way classifier) |
| han2ids v0.5 | 0.7753 | 0.6218 | yes |

Two things about that table are easy to get wrong. GlyphStudio's IDS branch is an
**independent system, not a repackaging of these weights**: PPLCNetV4
(`temp/gs/glyphstudio/vendor/backbone_torch.py`, a port of PaddleOCR's `rec_lcnetv4`)
plus a 4-layer `nn.TransformerDecoder` and its own 3,459-token vocabulary (3,176 part
characters, 136 stroke programs, 16 operators, 131 parameterised operators). That
vocabulary is why its `vs_ids` tops out near 0.7551: it writes one level (lv1) and
cannot express lv2 or lv0, so 0.7432 is a design ceiling rather than a weak model.
Whether its training covered these 4,298 characters cannot be read out of the
package, which is why the column says `unknown` and not `no` — the `vs_char` gap
(0.9344 vs 0.9646) therefore has no established cause.

The step that produced the jump was a vocabulary bug, not a model change: the
tokenizer decomposed every `#(...)` stroke-chain primitive into bracket tokens and
never rebuilt it, so **23.7% of the holdout labels could not be produced by any
token sequence**. Adding the 145 primitives the *training* labels use as single
tokens (`tools/build_vocab_primitives.py`, 235 → 380, old ids unchanged, all 47
holdout primitives already occur in training) takes the training round-trip from 77%
to 100% and moves `vs_char` from 0.7144 to 0.9244. Structural data bought the rest:
`tools/leaf_coverage.py` shows every holdout leaf already occurs in training, so the
task is unseen *arrangements*, and `tools/gen_compose_nested.py` renders real trees
(operator at the root, children that are leaves or further operators) rather than the
flat two-part compositions. Full analysis:
[`docs/2026-11-17-exceeding-report.md`](docs/2026-11-17-exceeding-report.md) §6.7.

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

### Measuring against other systems

`vs_char` ("does the answer describe the gold character") and `vs_ids` ("does it
describe the gold label") are the only two columns that mean the same thing across
dialects, so they are produced by one tool rather than by each comparison script:

```bash
# full 4,405-row holdout; --source hi/lo records which raster the images came from
.venv\Scripts\python.exe -m tools.eval_vs --ckpt temp/gen/vit3_best.pt --n 0 --source lo

# one command for the whole battery: accuracy, arrangement, open vocabulary, speed
powershell -File tools/run_final_battery.ps1 -Ckpt temp/gen/vit3_best.pt -Name vit3
```

Two checks exist because a closed-vocabulary reader can look strong by recognising
characters it has seen:

| Question | Tool |
| -------- | ---- |
| Can it describe a glyph that is **not a character**? | [`tools/open_vocab_probe.py`](tools/open_vocab_probe.py) — runs both systems on counterfactual compositions and scores the descriptions |
| Is the checkpoint's accuracy coming from its training exposure? | filter by `is_extj` in [`tools/train_gen.py`](tools/train_gen.py); the holdout characters never enter training, and `--mix-labels` rows are filtered the same way |

### Two data sources that are not the code charts

Both are generated once into their own directory and mixed in at train time
(`--mix-labels` / `--extra-images`), so the compiled fonts never enter git:

```bash
# 40 real typefaces x 20k characters at the measured 0.708 frame coverage (HISTORY 5.21.3)
.venv\Scripts\python.exe -m tools.gen_font_glyphs --out-dir data_fonts384 --workers 10
.venv\Scripts\python.exe -m tools.font_audit --out temp/gen/font_audit.json

# counterfactual compositions: real parts in arrangements that are not characters
.venv\Scripts\python.exe -m tools.gen_compose --count 150000 --out-dir data_compose
```

### Pretrained encoder

`--enc-vit` swaps the from-scratch Swin encoder for an ImageNet-21k ViT-S/16, which
is what finally gives the model absolute position (arrangement readout `keeps`
0.775 → 0.000) at 1/5 of the decode cost. Weights come from
`vit_small_patch16_224.augreg_in21k_ft_in1k`; if `huggingface.co` is unreachable,
set `HF_ENDPOINT=https://hf-mirror.com` before the first run.

```bash
.venv\Scripts\python.exe -m tools.train_gen --data-root data_hi \
    --image-size 224 --patch-size 16 --enc-vit \
    --mix-labels temp/gen/mix_big.jsonl --extra-images data_fonts384,data_compose \
    --init-from temp/gen/comp2_best.pt --init-partial --run-name vit
```


## Project layout

```
ocr/
├── generate.py           # data generation entry point
├── tools/                # training, evaluation and audit scripts
│   ├── train_gen.py      #   generative trainer (current models)
│   ├── grammar_decode.py #   grammar-constrained beam search
│   ├── eval_vs.py        #   the one cross-system ruler (vs_char / vs_ids)
│   ├── structure.py      #   deterministic IDS normal form (equivalence)
│   ├── exposure_audit.py #   holdout exposure / writability check
│   ├── scope_coverage.py #   declared-scope coverage on a label file
│   ├── open_vocab_probe.py   # does it describe glyphs that are not characters?
│   ├── gen_font_glyphs.py    # style-diversity corpus from real typefaces
│   ├── gen_compose.py        # counterfactual arrangements (not characters)
│   ├── font_audit.py         # per-font weight audit before mixing
│   ├── tta_eval.py           # multi-view decoding / selector ceiling
│   └── structure_readout.py  # counterfactual arrangement test
├── ids2img/              # IDS → image
│   ├── layout.py         #   learned layout engine
│   ├── renderer.py       #   kage-engine integration
│   ├── glyphwiki.py      #   GlyphWiki data loading
│   └── engine.py         #   high-level interface
├── model/                # OCR model
│   ├── model.py          #   Swin/ViT encoder + Transformer decoder
│   ├── encoder.py        #   from-scratch Swin (window attention)
│   ├── vit_enc.py        #   pretrained ImageNet-21k ViT-S/16
│   ├── tokenizer.py      #   IDS tokenizer
│   ├── dataset.py        #   data loading
│   └── train.py          #   training loop
├── idsparser/            # IDS parsing library
├── docs/                 # reports and measurements
├── paper/                # ICDAR 2027 submission: LNCS skeleton, rules and plan
├── temp/
│   ├── dump/             #   GlyphWiki outline data
│   ├── kage-engine-dev/  #   kage-engine, Python port
│   └── idskage-master/   #   IDS → Kage format
└── ids/                  # IDS databases
```
