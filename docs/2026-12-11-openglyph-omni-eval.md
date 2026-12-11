# OpenGlyph-Omni 与 OpenGlyph-OCR-IDS：模型审计与单字评测

日期：2026-12-11  
对象：[`OpenGlyph/OpenGlyph-Omni`](https://huggingface.co/OpenGlyph/OpenGlyph-Omni)，
旧单行版 [`OpenGlyph/OpenGlyph-OCR-IDS`](https://huggingface.co/OpenGlyph/OpenGlyph-OCR-IDS)，
基座 [`OpenGlyph/OpenGlyph-OCR-0`](https://huggingface.co/OpenGlyph/OpenGlyph-OCR-0)。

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

| 输入 | 条数 | Omni top-1 |
| --- | --: | --: |
| 单字当单行，unencoded | 200 | **0.165**（33/200） |
| 单字当单行，encoded（对照） | 100 | 0.61（61/100） |
| 8 字合成行，unencoded | 160 | 0.156（25/160） |
| 4×4 合成页 | — | 输出错乱，无法逐格评 |
| 真实字典页 p67 | — | 633 个字全输出 `878`，98.8 s，不可用 |

同一批 200 unencoded crop：

| 系统 | top-1 |
| --- | --: |
| compactStruct | **0.58**（full 0.6017） |
| GlyphStudio | **0.7840** |
| OpenGlyph-Omni（单行） | 0.165 |

## 4. 解释

- Omni 在 **Hanzihai 单字/字典页**上严重 OOD：它读的是**成行/整页的正文**，不是字典字头网格；
  单字被当成一行，模型会按“整行文字”先验输出；真实字典页又被密集排版拖崩。
- 这不是“Omni 比我们弱”的公平结论；它的原生 benchmark 是 `pro-test` 56.3–59.3% IDS、
  `Real-6` 5.13% CER（整页/切行），和我们的单字 unencoded 不是同一任务。
- 旧版 `OpenGlyph-OCR-IDS` **只有 MLX**，Windows/CUDA 无法直接跑；README 明确说它针对
  现代横排论文长行，不是单字分类器。

## 5. 结论

- **不能把 Omni 当作 Hanzihai 单字 IDS 的 drop-in baseline**；0.165 是输入范式不匹配，
  不是模型能力上限。
- 若要公平对比，需要**带页面/行上下文、且有逐字 IDS 标签**的语料；Hanzihai 是字典字头，
  Omni 自己的评测也不是这种版式。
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
