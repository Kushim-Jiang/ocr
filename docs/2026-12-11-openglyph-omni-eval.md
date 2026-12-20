# OpenGlyph-Omni 与 OpenGlyph-OCR-IDS：模型审计与单字评测

日期：2026-12-11  
对象：[`OpenGlyph/OpenGlyph-Omni`](https://huggingface.co/OpenGlyph/OpenGlyph-Omni)，
旧单行版 [`OpenGlyph/OpenGlyph-OCR-IDS`](https://huggingface.co/OpenGlyph/OpenGlyph-OCR-IDS)，
基座 [`OpenGlyph/OpenGlyph-OCR-0`](https://huggingface.co/OpenGlyph/OpenGlyph-OCR-0)。

> **2026-12-15 补记**：Omni 的低分不能归因于「输出词表没有笔画链」。它确实只有字符叶子
> + 12 个标准算子（没有 `#(...)`），但 Hanzihai unencoded 的 gold 本身 90.6% 是字符级
> （前 200 行 80%），方言上限是 0.80，而模型只到 0.17（旧报告 0.29 未复现）。见
> [`2026-12-15-omni-vocab-ceiling.md`](./2026-12-15-omni-vocab-ceiling.md)。

## 1. 模型关系

```
Qwen3.5-0.8B-Base
  └─ Xiaomi-OCR-0
      └─ OpenGlyph-OCR-0
          ├─ OpenGlyph-OCR-IDS   （旧，单行，MLX only）
          └─ OpenGlyph-Omni      （新，整页，PyTorch）
```

Omni 权重：`base/model.safetensors` 1.69 GB、`openglyph-ocr-0` 786 MB、
`page_joint` 135 MB、`speller_long20k` 146 MB、几个小头。纯 PyTorch，本机
RTX 4060 Ti 8 GB 以 `bfloat16` 可加载（19.7 s），但未装 `causal_conv1d` /
`flash-linear-attention`，解码是参考实现，约 1–3 s/字。

## 2. 评测协议

因为 Omni 是整页/单行 OCR，不是单字分类器，先做三种输入：

1. **单字当单行**：Hanzihai crop 等比缩到高 128，居中放到 905×128 白底单行，`read_page(mode="fast")`；
2. **8 字合成行**：8 个 unencoded crop 排成 905×128 一行，用输出 `glyphs[].bbox_px` 按 x 分箱回每格；
3. **4×4 合成页**：16 个 crop 排成 4×4 页；
4. **真实 Hanzihai 字典页**：`hanzihai.pdf` 第 67 页（4196×6140）。

所有结果都按本仓库 `Normalizer`（lv0）与 Hanzihai gold IDS 对比。

## 3. 结果

### 3.1 原始 `read_page`（单字当单行）

| 输入 | 条数 | Omni top-1 |
| --- | --: | --: |
| 单字当单行，unencoded | 200 | **0.165**（33/200） |
| 单字当单行，encoded（对照） | 100 | 0.61（61/100） |
| 8 字合成行，unencoded | 160 | 0.156（25/160） |
| 4×4 合成页 | — | 输出错乱，无法逐格评 |
| 真实字典页 p67 | — | 633 个字全输出 `878`，98.8 s，不可用 |

### 3.2 改造输入/输出：直接走 Omni 的 speller

把单字 crop 先 `encode_page` 成 canonical 图，再对**全图 ROI** 调 `decode_roi(beam_size=3)`，
输出 `<ids>` / `<gw>` / Unicode 统一解析回本仓库 IDS；`<gw:u2ff0-u4e00-u4e8c>`
按 hex 还原，`<gw:ebag_*>` 走 `canon.json` 反表。

| 输入 | 条数 | Omni speller |
| --- | --: | --: |
| unencoded 单字 | 200 | **0.29**（58/200） |
| encoded 单字 | 100 | 0.73（73/100） |

同一批 200 unencoded crop：

| 系统 | top-1 |
| --- | --: |
| compactStruct | **0.58**（full 0.6017） |
| GlyphStudio | **0.7840** |
| OpenGlyph-Omni（adapt speller） | 0.29 |
| OpenGlyph-Omni（raw read_page） | 0.165 |

### 3.3 旧版 OpenGlyph-OCR-IDS：找到了，但本机跑不了

[`OpenGlyph/OpenGlyph-OCR-IDS`](https://huggingface.co/OpenGlyph/OpenGlyph-OCR-IDS) 的
`requirements.txt` 是 `mlx==0.32.3` / `mlx-vlm==0.3.12`，`model.py` 直接 `import mlx.core`；
它是 **Apple MLX 单行模型**，没有 PyTorch 权重/代码，Windows/CUDA 不能直接跑。

我试过把它的 `speller.safetensors`（200 个 key，与 Omni speller 同构）直接塞进 Omni 的
PyTorch 管线，模型能加载，但 200 行 unencoded 只有 **1/200 = 0.005**。原因是 OCR-IDS 的
speller 绑定它自己的 tokenizer、`ids-tables.json`、part rows 和输出行，不能只换权重；
这不是 OCR-IDS 的真实成绩，也不能拿它当 baseline。

要忠实地跑 OCR-IDS：需要 macOS/MLX，或把它的 MLX reader/opener/part-reader/speller
完整移植到 PyTorch。当前环境两者都没有，所以 **OCR-IDS 暂时没有有效数字**。

## 4. 解释

- 改造输入/输出后，Omni 从 0.165 抬到 **0.29**：说明它的 **speller** 是比整页 reader
  更合适的单字接口；但 0.29 仍远低于我们的 0.58 / GS 0.784。
- 即使是最接近的模块，Hanzihai 单字仍是它的 OOD：它训练在 **208px 正文 ROI** 上，
  不是字典字头/书刻单字；`encoded` 0.73 也显著低于我们在单字上的 0.975。
- 真实字典页和合成页都失败，说明它的版式假设（正文行/页）与 Hanzihai 字头网格不兼容。
- 这不是“Omni 全面弱”的结论；它的原生 `pro-test`/`Real-6` 整页任务是另一套指标。
  但在**我们的测试要求（单字 unencoded IDS）**下，改造后的 Omni 仍没有竞争力。

## 5. 结论

- **不能把 Omni 当作 Hanzihai 单字 IDS 的 drop-in baseline**；raw 0.165、改造 speller 0.29，
  但仍远低于 0.58/0.784。这个 0.29 是“最接近的可用接口”，不是模型能力上限。
- 若要公平对比，需要**真实正文页面/行上下文、且有逐字 IDS 标签**的语料；Hanzihai 是
  字典字头网格，Omni 的合成页也崩，说明版式是关键变量。
- 在当前任务（Hanzihai 单字 unencoded）上，**没有证据表明 Omni 超过 compactStruct 或 GS**；
  它的强项是整页正文/拓片 OCR，不是单字结构泛化。
- 若继续用 Omni，正确做法是：把它当**页面检测+阅读器**，在真实书页上评字级指标，而不是
  喂单字 crop。

## 6. 复现

```powershell
# 模型与代码
# 1) 设置 HF_ENDPOINT=https://hf-mirror.com，按需下载
# 2) 安装 transformers==5.18.0, tokenizers>=0.23, safetensors
python -m openglyph_omni page.png --mode fast
```

本机模型目录：`temp/openglyph_omni/`（约 2.9 GB）。
