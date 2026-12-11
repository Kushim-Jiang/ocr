# Omni 单字页式测试语料

20 页、640 个 **真实 Hanzihai unencoded 字头 crop**，按 4 列 × 8 行排成字典字头/正文混合页，
每格 128×128，页 1360×1640。`meta.json` 给出每格的 `ziid`、gold IDS、像素框。

## 用途

给 OpenGlyph-Omni 这类**整页/行 OCR**模型一个“页面上下文”的输入，而不是单字 crop；
仍按逐字框评 IDS，和本仓库/GS 的单字结果可比。

## 复现

```powershell
python benchmarks/omni_pages/build.py   # 需要 temp/hanzihai_16k（Hanzihai 16k 实体化）
```

## Omni 实测

| 输入 | Omni 逐字 top-1 |
| --- | --: |
| 20 页页式（`read_page`） | 失败：每页 20–30 个框、大量重复/合并，无法稳定逐格对齐 |
| 单字→speller（`decode_roi`，我们的适配接口） | **0.29**（200 行 unencoded） |
| 单字→line reader（raw） | 0.165（200 行） |

同一批 200 unencoded：compactStruct **0.58**，GS **0.784**。

结论：页面上下文没有救回 Omni 的 Hanzihai 单字；它的版式假设（正文行/页、208px ROI）
与字典字头网格不兼容。语料保留，供后续换模型/换版面实验。
