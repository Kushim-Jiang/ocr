# IDS / OCR 文献扫描（2026-11-19）

问题：除了已知的 Lin et al.、DTRNet、IDSpect，是否存在 **text-to-IDS / han-to-IDS /
image-to-IDS** 的正式论文，或者别的任务实际上就在做这件事？

## 检索范围

- OpenAlex Works API，16 组查询，去重后 **1,083 条**唯一记录。
  查询覆盖 `ideographic description sequence`、`IDS Chinese character`、
  `Chinese character decomposition`、`radical sequence`、`stroke sequence`、
  `structure-aware Chinese character`、`image to IDS`、`text to IDS`、
  `han to ids`、`glyph structure`、`character error correction IDS` 等。
- arXiv API 精确检索 `"ideographic description sequence"`：**9 条**。
- 另外检查了 GitHub 的 DTRNet、IDSpect、Lin et al. 作者仓库与 HF model 页面。
- 1,083 条按标题/摘要做关键词筛选，28 条进入高相关集合；再逐条读摘要与任务定义。

> 说明：这不是“读完 1,000 篇全文”，而是 1,000+ 条记录的标题/摘要横扫 + 高相关集合精读。

## 结论

**没有找到第四篇“把 image 直接转成完整 IDS 字符串”的正式论文。**

直接相关的仍然只有三篇：

1. **Lin, Wang, Hung, IVCNZ 2025**  
   目标是自动生成汉字 description sequence，降低字符库/输入法的 IDS 人工标注成本。
   任务定义是 sequence generation，不是端到端 OCR。

2. **DTRNet, ACM MM 2026**  
   目标是手写文本行识别 + 假字检测。text branch 转写整行，radical branch 预测 legal IDS
   做字典合法性验证；IDS 是辅助证据，主输出是文本行与 `X` 标记。

3. **IDSpect, arXiv 2609.37569**  
   目标是 text-to-image 的渲染质量。expert IDS recognizer 把生成图 crop 转成 IDS，
   IDSpect 用它与目标 IDS 对齐做 reward；recognizer 训练后丢弃，不作为独立 OCR 评测。

## 其他“用了 IDS 但不是 image-to-IDS”的工作

这些容易被误判成“已经在做同一件事”，实际任务不同：

| 工作 | 用 IDS 做什么 | 是否输出 IDS |
| --- | --- | --- |
| CDF (arXiv 2307.16253) | 解码 IDS 做手写错字纠正 | 是，但任务是 error correction，不是开放词表识别 |
| TextVerifier (arXiv 2610.19551) | 把目标字符的 IDS 喂给 verifier，判断渲染是否正确 | 否，输入 IDS |
| CNM-BERT (arXiv 2608.05167) | 把 IDS 解析成树，注入 BERT 的字符表示 | 否，输入 IDS |
| GL-HPN (arXiv 2605.08814) / CCR-CLIP (ICCV 2023) | 用 IDS 做字符检索/零样本分类 | 否，输出字符 |
| IF-Font / composite character generation | 用 IDS 控制字体/字形生成 | 否，方向相反 |
| A Structural Query System for Han Characters (2014) | 用 IDS 做字形检索 | 否，检索系统 |

这些工作说明 IDS 已经是一个成熟的**表示**，但没有人把它当作**识别输出语言**来评测。

## 公开实现（不是论文）

- **GlyphStudio 0.1.0**：第三方包，一层分解，3,459 词表；有 `model.pt` + `ensemble_1.pt`。
- **han2ids v0.5**：公开权重，字符级 10,428 词表，39.2 M。
- **ocr_ids**：公开实现，但声明范围只覆盖扁平 `⿰⿱⿲⿳` 且子节点全为叶部件；在 Ext J 上
  约 1.3% 覆盖，不能作为完整 baseline。

DTRNet 只有代码、没有 checkpoint；Lin et al. 与 IDSpect 没有公开代码/权重。
详见 [2026-11-19-external-model-audit.md](2026-11-19-external-model-audit.md)。

## 对论文的写法

可以写：

> 在我们检索到的公开文献中，直接生成 IDS 的工作只有三篇，且任务分别是 annotation、
> faked-character detection 和 rendering reward；没有工作把 single-glyph open-vocabulary
> image-to-IDS 作为识别任务，并用 description-level metric 在 unseen characters 上评测。

不要写“我们是第一篇 image-to-IDS”：Lin et al. 已经是正式论文，DTRNet 也明确输出 IDS。
站得住的是“第一个把这个任务作为 open-vocabulary 识别与评测问题来研究”。
