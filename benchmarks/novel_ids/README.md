# Novel-IDS: controlled compositional-generalisation benchmark

5,000 **unseen IDS strings** (not in `ids/ids_lv0.txt`, our codechart recursive labels or
the structure-composition labels), rendered in three styles. `labels.jsonl` is the fixed
manifest; `audit.json` records counts and the SHA-256 of the labels.

- `build.py` regenerates the images deterministically from `data_fonts384`, `ids/`, and
  the training-label files. It writes `images/` next to this README.
- The generator filters each candidate IDS against the dictionary and both training
  label sets before rendering.
- No model was trained on these images.

## Evaluation

Ours = `compactStruct_last.pt` (beam 4); GS = official two-model ensemble (beam 5).
Both are zero-shot; the same `Normalizer` (lv0) is used.

Headline uses depth 1–2, the depth range of real glyphs (Hanzihai gold is 99.3% depth≤2):

| depth | n | ours | GS |
| --- | --: | --: | --: |
| 1–2 | 2,917 | **0.7587** | **0.5228** |
| 1 | 1,937 | 0.9479 | 0.7001 |
| 2 | 980 | 0.3847 | 0.1724 |
| 3 (unrealistically deep) | 5,892 | 0.0160 | 0.0051 |
| 0 (single leaf, not a composition) | 4,674 | 0.974 | 0.945 |

By style (depth 1–2): Song 0.7609/0.5161, Kai 0.7803/0.5481,
book-degraded 0.7401/0.5104. By operator, ours also leads; GS is ≈0 on `⿸`/`⿺`
(0.0057/0.0000).

## Reproduce

```powershell
python benchmarks/novel_ids/build.py
python -m tools.ws2024 eval --ckpt temp/gen/compactStruct_last.pt `
    --labels benchmarks/novel_ids --n 0 --out temp/gen/novel_ours.json
python temp/gs_hanzihai_eval.py --dir benchmarks/novel_ids --out temp/gen/novel_gs.json
```

Images are not committed (≈239 MB); `build.py` regenerates them from the committed
manifest and the local font/dictionary corpora.
