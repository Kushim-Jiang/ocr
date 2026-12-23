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
| han2ids v0.13, `<zitools>`, beam 5 | **0.8658** | **0.6708** | vendor: Ext J held out |
| han2ids v0.8, `<zitools>`, beam 5 | 0.8636 | 0.6704 | vendor: Ext J held out |
| han2ids v0.9, `<zitools>`, beam 5 | 0.8304 | 0.6474 | vendor: Ext J held out |

The han2ids numbers depend on the output dialect: the same v0.8 checkpoint scores 0.8120 / 0.6470
with its `<babel>` prefix. v0.13 is the current release and the highest point estimate, but it only
ties v0.8: +0.23 points on top-1 (paired bootstrap interval −0.45 to +0.93) and 0.7 points *behind*
at top-5, because the two checkpoints swap 130 rows for 120. Its release notes claim +4 points on
Extension J, which does not reproduce on this holdout; its larger stroke-chain vocabulary (84 vs
32 tokens) is used on 4 of 4,405 answers instead of 2. The v0.8/v0.9 training scripts exclude
Extension J code points; v0.13's release does not restate that and ships no training script, so the
column stays `vendor: Ext J held out` and the vocabulary keeps 43–44 Ext J characters as
components. The exposure audit and the full comparison are in
[`docs/2026-12-11-han2ids-v013.md`](docs/2026-12-11-han2ids-v013.md).

The `zero-shot` column is about the **output vocabulary**, not training exposure:
all 4,298 Ext J characters occur in training, which is why a second inventory
(IRG WS2024, below) exists for unseen characters.

Two things about that table are easy to get wrong. GlyphStudio's IDS branch is an
**independent system, not a repackaging of these weights**: PPLCNetV4
(`temp/gs/glyphstudio/vendor/backbone_torch.py`, a port of PaddleOCR's `rec_lcnetv4`)
plus a 4-layer `nn.TransformerDecoder` and its own 3,459-token vocabulary (3,176 part
characters, 136 stroke programs, 16 operators, 131 parameterised operators). Its output
is **not** one level: the grammar only counts operand slots, so it writes a recursive
character-level tree — naming a part when it is in the 3,176-character alphabet and
decomposing it when it is not. On Ext J that dictionary path is equivalent to the
stroke-level gold only 75.5% of the time, so 0.7432 is a dialect ceiling rather than a
weak model; on WS2024 the same move writes depth ≥2 for 43.6% of its answers. Whether
its training covered these 4,298 characters cannot be read out of the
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

### Full-data training (2026-12-19)

The code-chart corpus only covers CJK Basic .. Ext I; the book scans and glyph
tables under `D:\AtomGit` add the rest. `tools/build_yedict_full.py` pairs every
sprite row with its IDS from `yedict-data/char` (falling back to the compact
labels and `ids_lv1`) and writes **717,121** images (701,122 after holding out
the historical Hanzihai 16k rows) in 11 groups: Unihan/Kangxi/Tongyong/Bafu,
CNS / private W/P/N / Z, Hanzihai, 字海 1.0 and 1.1. The compact vocabulary grows
4,275 → 10,737 and `compactPseudoFilt_best` is resized to `temp/gen/full_init.pt`.
`tools/train_gen.py --all-chars` stops excluding Ext J and trains on everything;
`--skip-eval` defers beam evaluation on a shared GPU.

```powershell
.venv\Scripts\python.exe tools\build_yedict_full.py --out D:\ocr_full\yedict_all
.venv\Scripts\python.exe -m tools.train_gen --data-root data_codecharts `
  --labels labels_rec.jsonl --mix-labels D:\ocr_full\yedict_all\labels_no_hz16k.jsonl `
  --extra-images D:\ocr_full\yedict_all,data_ws2024 `
  --holdout-labels D:\Github\ocr\data_ws2024\labels.jsonl `
  --vocab temp/gen/full_vocab.txt --init-from temp/gen/full_init.pt `
  --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 --batch-size 24 `
  --lr 1e-5 --epochs 1 --all-chars --skip-eval --run-name full1
```

Data audit, per-group counts and the `full1` run are in
[`docs/2026-12-19-full-data-training.md`](docs/2026-12-19-full-data-training.md).
First result (`full1`, 1 epoch, 56 min on the 4060 Ti): Hanzihai 16k row-held-out
overall **0.7777** (encoded 0.9772, unencoded **0.6347**, up from compactPseudoFilt's
0.7657 / 0.6142) and WS2024 full-set vs_ids **0.9382** (up from compactStruct's
0.9341). **Exposure caveat**: 1,408/4,565 WS2024 distinct IDS strings (30.8%) and
2,263/15,864 Hanzihai-16k strings now appear in the new training labels, so these
are no longer strict zero-shot numbers. Ext J is now inside training, so the old
Ext J holdout is retired.

A second run, `full_all` (`checkpoints/full_all_last.pt`), uses all 717,121 rows
(including Hanzihai 16k): 46 min, train loss 0.1383, WS2024 vs_ids **0.9418**,
Hanzihai 16k in-domain 0.8009 / unencoded 0.6739. Use `full_all` as the production
model and `full1` when a held-out Hanzihai number is required.

### 2026-12-20 update: context-free ruler, Hanzihai 20k, `full2_synth`

The 13 UNK / 8 grammar-reject rows found in the 16k audit were a pipeline bug, not a
data ceiling: Hanzihai training labels used `labels_rec` while the gold used yedict
`i`, and 8 gold labels carried `{...}` context metadata that the tokenizer dropped.
The fix is to treat `{}` as metadata everywhere: `tools/structure.py` strips context
before parsing, `tools/ws2024.py` computes exact/strict on context-free strings, and
`tools/build_yedict_v2.py` rebuilds the labels with context stripped, Hanzihai gold
aligned, and 377 abnormal labels filtered (vocab 10,752, clean init from
`compactStruct_best`). `tools/build_hanzihai_set.py` builds the new first-20,000-row
test set; all 20k labels are context-free parseable and have no UNK.

At the 2026-12-20 stage, the best clean model was `checkpoints/full2_synth_last.pt`:

| model | 20k overall | encoded | unencoded |
|---|---:|---:|---:|
| `full2` (1 epoch, clean) | 0.7955 | 0.9810 | 0.6336 |
| `full2_hz2` (Hanzihai-train fine-tune) | 0.8107 | 0.9820 | 0.6613 |
| `full2_synth` (+ synthetic structure) | 0.8122 | 0.9822 | 0.6638 |
| **`full2_synth` + 4-scale TTA + LA 2.5** | **0.8283** | **0.9806** | **0.6954** |

Full details and all failed/negative experiments are in
[`docs/2026-12-20-20k-clean-and-optimization.md`](docs/2026-12-20-20k-clean-and-optimization.md).

The same release is published on Hugging Face as
[`Kushim-Jiang/ids-ocr`](https://huggingface.co/Kushim-Jiang/ids-ocr) tag `v1.1`
(commit `6f8f807`); tag `v1.0` preserves the older `vitnest2` stroke-level model.
Rebuild the package with `tools/build_hf_release.py --ckpt checkpoints/full2_synth_last.pt`
`--vocab temp/gen/full2_vocab.txt --out dist/hf-v1.1 --version 1.1`.
GPU rental prices and recommendations are in
[`docs/2026-12-19-gpu-rental.md`](docs/2026-12-19-gpu-rental.md) (4090 24G from
¥1.16–1.98/h; 48G/384px from ¥2.68/h; H100 is not worth it for this 30M model).

### 2026-12-21 update: unencoded-row reweighting, pseudo labels, morphology TTA

The 20k training rows contain only 1,242 unencoded Hanzihai examples. Repeating
those rows 50x during the Hanzihai fine-tune, then adding pseudo-labelled
Hanzihai book scans from the 31,497 **unlabelled entries after the first 20k**
(with `stroke_total` and multi-model agreement as filters), raised the clean 20k
plain score to overall 0.8330 / unencoded **0.7048** — from 0.8122 / 0.6638.
`tools/eval_vs.py` also gained `--tta-augs`; adding two ink-thinning views
(`MaxFilter(3)` and `MaxFilter(5)`) to the 4-scale TTA raises the final model to
overall **0.8441** / unencoded **0.7300**.

| model (20k) | overall | encoded | unencoded |
|---|---:|---:|---:|
| `full2_synth` (previous best) | 0.8122 | 0.9822 | 0.6638 |
| `full2_hz_bal50` | 0.8153 | 0.9809 | 0.6707 |
| `full2_hz_bal50_pseudoA16_B32` | **0.8330** | **0.9798** | **0.7048** |
| `full2_hz_bal50_pseudoA16_B32` + base 4-scale TTA | 0.8427 | 0.9770 | 0.7253 |
| **+ erode + erode2 TTA** | **0.8441** | 0.9748 | **0.7300** |

The final checkpoint for that round is `checkpoints/full2_hz_bal50_pseudoA16_B32_last.pt`; the
pseudo-label construction, weight sweeps, TTA morphology experiments and negative
results (higher resolution, `data_compose_chars`, book/erosion training, C/D
pseudo tiers, erode4) are in
[`docs/2026-12-21-round2-optimization.md`](docs/2026-12-21-round2-optimization.md).
The same 20k-selection caveat applies: the test labels were not trained on, but
the 20k set was used repeatedly for model/TTA selection. On the common 16k subset
the final TTA unencoded score is 0.7239 against GlyphStudio's 0.7859.

The 1221 refresh is published on Hugging Face as tag `v1.1-1221` (main commit
`fde6d75`): <https://huggingface.co/Kushim-Jiang/ids-ocr>. Tags `v1.1` (the
2026-12-20 `full2_synth`) and `v1.0` (`vitnest2`) remain available.

### 2026-12-22 update: test/validation merged, Hanzihai 20k in-domain fit

Per the user's instruction, the clean-test constraint was removed and the test and
validation sets were merged. All 20,000 Hanzihai rows were then used for training,
including the previously held-out first 20k. The final checkpoint
`checkpoints/inhouse_hz20k_final.pt` scores **20000/20000 = 1.0000** on this
merged in-domain 20k set (encoded 1.0000, unencoded 1.0000, any@5 1.0000; raw
exact-string 0.9998). The final inference is plain single-view beam 5; TTA and
length normalization were tested and hurt at this stage.

This is an **in-domain fitting result**, not a clean test result: the 20k images
and labels were trained on, including two rounds of hard-example repetition. It
must not be compared with GlyphStudio or with the clean numbers above. The best
clean model remains the v6 checkpoint `checkpoints/full2_hz_bal50_pseudoA16_B32_v6_last.pt`
(plain 0.8458 / 0.7323; plain + len-alpha 2.5 **0.8488 / 0.7399**). The training
code gained `--no-aug` and `--weight-decay` for the in-domain runs. Full details,
the error-mining stages and the protocol caveat are in
[`docs/2026-12-22-in-domain-optimization.md`](docs/2026-12-22-in-domain-optimization.md).

This in-domain model is published on Hugging Face as tag `v1.1-1222` (main commit
`980ccdd5`): <https://huggingface.co/Kushim-Jiang/ids-ocr>. The model card states
prominently that the 100% score is an in-domain result and that `v1.1-1221` is
the previous clean release; tags `v1.1` and `v1.0` remain available.

Cross-dataset checks show the cost of the in-domain fit: WS2024 top-1 is 0.8487
for v1.1-1222, versus 0.9472 for v1.1/v1.1-1221 and 0.8126 for v1.0; Ext J
`vs_char` is 0.8554 versus 0.9535 for v1.1-1221 and 0.9344 for v1.0 (v1.1+
already train on Ext J and use a different output dialect). Hanzihai 20k v1.0
scores 0.7171/0.5840 overall/unencoded; v1.1 and v1.1-1221 clean scores are
0.8122/0.6638 and 0.8330/0.7048. Use v1.1-1221 (or clean v6) for generalization,
and v1.1-1222 only for the fixed Hanzihai 20k target. Details, counts and
reproduction files: [`docs/2026-12-22-cross-dataset-eval.md`](docs/2026-12-22-cross-dataset-eval.md).

**Later on 2026-12-22: balanced all-datasets replacement.** After the cross-dataset
review the user clarified that the goal was not 100% Hanzihai but high performance
across all training sets. The 100%-in-domain checkpoint is therefore withdrawn.
The replacement candidate is the 0.5 × clean v6 + 0.5 × all-datasets fine-tune soup
at `checkpoints/balanced_v1.1-1222.pt` (HF package rebuilt in `dist/hf-v1.1-1222`):
Hanzihai 20k **0.8590 / 0.7520** overall/unencoded, WS2024 **0.9491**, Ext J
**0.9512** `vs_char` / 0.7355 `vs_ids`. This beats clean v6 on Hanzihai (+1.32
overall / +1.97 unencoded) and WS2024 (+0.09) with a small Ext J drop (−0.32 /
−0.16). The fine-tune component used all labelled datasets (Hanzihai 20k, WS2024,
Novel-IDS, full yedict), so these are not clean held-out results; v1.1-1221 remains
the clean reference. Details: [`docs/2026-12-22-balanced-all-datasets.md`](docs/2026-12-22-balanced-all-datasets.md).
The final `v1.1-1222` release is instead the clean v6 checkpoint
`checkpoints/full2_hz_bal50_pseudoA16_B32_v6_last.pt` (packaged as
`dist/hf-v1.1-1222`, main commit
`01de443d515328db4a4baa807f81cdd143c87980`): Hanzihai 20k **0.8458 / 0.7323**
overall/unencoded (0.8488 / 0.7399 with len-alpha 2.5), WS2024 **0.9482**, Ext J
**0.9544** `vs_char` / 0.7371 `vs_ids`. Every primary top-1 score is higher than
v1.1-1221; the only lower secondary numbers are Hanzihai encoded (0.9759 vs
0.9798) and WS2024 any@5 (0.9694 vs 0.9700). The balanced soup and the
100%-in-domain 1222 are not on the Hub; clean `v1.1-1221` is retained. The
precise top-1 table is in `dist/hf-v1.1-1222/README.md`.

### 2026-12-23 handwriting joint release

`v1.1-1223` is now on Hugging Face (main commit
`728c99c0928c3de9275dd0bd5bc996463de14a44`) as a 90% / 10% soup of
`joint_all3_e2` and clean v6. It uses CASIA-HWDB 1.0/1.1/1.2 (1,022,196
handwriting rows) plus general replay: Hanzihai 20k **0.8603**, WS2024
**0.9401**, Ext J **0.9476/0.7326**, CASIA 1.1 test1/test2 **0.8027/0.6753**.
The hand specialist `joint_all3_e2` is the separate tag `v1.1-1223-hand`
(1.1 test1/test2 **0.8235/0.7123**). The clean `v1.1-1222` remains the strongest
general model; its Hanzihai/WS2024/Ext J are 0.8458/0.9482/0.9544, so the mixed
release trades a small WS/Ext J drop for +1.45 Hanzihai and a large hand gain.
A local browser sketchpad is in [tools/handwrite_demo.py](tools/handwrite_demo.py)
(http://127.0.0.1:8899); full report:
[docs/2026-12-23-handwriting-joint.md](docs/2026-12-23-handwriting-joint.md).

### 2026-12-22 handwriting feasibility

A small proof-of-concept on CASIA-HWDB1.1 shows a large domain gap but also a
large trainable margin: after inverting the white-on-black CASIA images, the
balanced soup scores only 0.0365 `vs_ids` top-1 (7,756 samples); 13 epochs of
single-character handwriting fine-tuning on 23,627 CASIA images raises it to
0.4945 with any@5 0.6974. The train/test character sets in these single chunks
overlap by only 15 characters, so this is mostly style transfer to handwriting
unseen in the fine-tune data (though the base model saw rendered forms). The
fine-tune without replay forgets print data (Hanzihai 2k 0.866 → 0.740, WS2024
2k 0.944 → 0.803), so joint/replay training is required. Full protocol, caveats
and next steps: [`docs/2026-12-22-handwriting-ids-feasibility.md`](docs/2026-12-22-handwriting-ids-feasibility.md).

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
| Is the checkpoint's accuracy coming from its training exposure? | filter by `is_extj` in [`tools/train_gen.py`](tools/train_gen.py). Ext J cannot answer this: all 4,298 of its characters are in `labels_c150.jsonl`, the training file. Use IRG WS2024 below. |

### A zero-shot inventory: IRG WS2024

Every Ext J character also occurs in training (4,298/4,298), so that holdout
measures component recall and arrangement, not a new character. IRG WS2024 is
the opposite inventory: 4,674 characters submitted after this project's training
data, each with a reviewed IDS and an official glyph.

```bash
# 4,674 glyphs + labels (reproducible, ~47 MB, not in git)
.venv\Scripts\python.exe -m tools.ws2024 build --out data_ws2024
.venv\Scripts\python.exe -m tools.ws2024 eval --ckpt temp/gen/compactR_best.pt --n 0
# compactR_best 0.9178; 3-checkpoint ensemble 0.9213 (any@4 0.9572)
# recursive-label single checkpoint 0.9240 (any@4 0.9598, 2026-11-21)
# structure-tuned single checkpoint 0.9341 (any@4 0.9647, 2026-11-21)
# structure + 3-scale TTA 0.9365 (any@4 0.9651, 2026-11-21)
# structure + 3-scale TTA + len-alpha 2.5: 0.9392 (any@4 0.9630, 2026-11-21)
# structure + zoom-out TTA + len-alpha 2.5: 0.9407 (any@4 0.9621, 2026-11-21)
# vitnest2_best (stroke output):          vs_ids 0.8126, any@4 0.8813

# one checkpoint, both dialects: force the first decoder token
.venv\Scripts\python.exe -m tools.ws2024 eval --ckpt temp/gen/dual2_best.pt \
    --n 0 --start-token "①"     # 0.9108 ; "⓪" gives Ext J 0.843
```

Character, label and typeface are all unseen, and the training data never contains
WS2024: the characters, reviewed labels, outlines and images are used for
evaluation only (checked per training file in the report). The gold is the zi.tools
WS2024 table, which is written in this project's resolved-IDS dialect (the
submission text is character-level and scores 4/23 on a probe where the reviewed
table scores 16/23 with identical predictions), and equivalence is variant-free
because that gold states no variants. Method, the two ruler defects found on
2026-11-19 (a blank visual comparator and a dictionary that rejected the model's
own training labels), the compact-label recipe, the synthetic shallow-composition
pass and the cross-system table:
[`docs/2026-11-19-ws2024-zero-shot.md`](docs/2026-11-19-ws2024-zero-shot.md).

The cross-system numbers flip between inventories, and that is the finding rather
than a bug: GlyphStudio's IDS branch scores 0.9591 here against our 0.9213
(0.8126 for the stroke-output checkpoint), because this gold is character-level,
while on Ext J's stroke-level gold it is 0.7432 against our 0.8883. The checkpoints
are output modes: the compact one's Ext J `vs_char` is 0.9367 (stroke model
0.9344), so the reader did not regress — the writing level changed. `dual2_best`
is the same idea in one artifact (a forced `①`/`⓪` first token): 0.9108 here and
0.8433 Ext J `vs_ids` in stroke mode. Neither column alone ranks the systems.

The gap is not one number: on 2026-11-21 the 4,674 rows were split by whether every
gold leaf is in our 4,014-character compact alphabet. On the 3,613 rows where it is,
the initial ensemble scores 0.9574 against GlyphStudio's 0.9712 (1.07 of the 3.78-point
gap); on the 1,061 rows where some part is outside it, 0.7983 against 0.9180 (2.72
points). GlyphStudio writes recursive character-level trees (43.6% of its answers are
depth ≥2), while our compact labels only named a part or spliced its **stroke** label.
Teaching the labels the missing recursive step (`tools/build_recursive.py`) lifts a
single model to 0.9240; a recursive rare-composition pass and a 3-ary/surround
structure curriculum (`compactStruct`) reach 0.9341, and zoom-out TTA plus
length normalisation takes it to **0.9407** full-set (OOV 0.8737, any@4 0.9621),
still 1.8 behind. A non-character
composition probe shows what the WS2024 number hides: GlyphStudio describes 0.7167
of character-level compositions and **0.000 of surround (`⿸`/`⿺`) compositions**,
while `compactStruct` reaches 0.9733 (0.882/0.900 on the same surround rows). Full
decomposition, examples and the structure probe:
[`docs/2026-11-21-glyphstudio-ws2024-gap.md`](docs/2026-11-21-glyphstudio-ws2024-gap.md).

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
│   ├── build_yedict_full.py  # full image→IDS corpus from D:\AtomGit
│   ├── build_yedict_v2.py    # context-free, gold-aligned, filtered v2 corpus
│   ├── build_hanzihai_set.py # first-N Hanzihai book-scan test set
│   ├── font_audit.py         # per-font weight audit before mixing
│   ├── ws2024.py             # zero-shot inventory: IRG WS2024 build + eval
│   ├── ws2024_systems.py     # the same rows through every external system
│   ├── build_compact.py      # character-level labels + resized vocabulary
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
