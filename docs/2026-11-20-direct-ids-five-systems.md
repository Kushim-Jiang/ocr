# Direct IDS output：五个材料的实现细节与论文放置建议

日期：2026-11-20  
对象：Lin et al. (IVCNZ 2025)、DTRNet (ACM MM 2026)、IDSpect (arXiv 2609.37569)、
GlyphStudio 0.1.0、han2ids v0.5。

结论先行：**Related Work 不适合放五段实现细节。**  
建议 Related Work 只保留“目标差异”一段 + 一张五行表；真正实现细节放
Section 6.1（External systems）或 supplementary。原因和具体写法见最后一节。

---

## 一张表

| | Lin et al. 2025 | DTRNet 2026 | IDSpect 2026 | GlyphStudio 0.1.0 | han2ids v0.5 |
| --- | --- | --- | --- | --- | --- |
| 输入 | glyph image | 手写文本行 image | 生成图中的 text crop | 单字 image | 单字 image |
| 输出 | description sequence（stroke/component + structural symbols） | 文本行 + 每字 legal IDS | IDS token sequence | 一层分解（lv1） | 字符级 IDS |
| 输出粒度 | stroke / component | 字符级 IDS，最多 25 token/字 | IDS token，max 100 | 3,459 词表，一层 | 10,428 词表，字符叶 |
| 是否递归到 primitive | 论文比较 stroke/component 两种数据集；具体深度未在摘要说明 | 否：334 个 IDS token，3,020 字 lexicon | 基于 BabelStone，递归深度上限 10 | 否：一层 | 否：字符叶，无 stroke program |
| 模型 | Transformer（具体 encoder/decoder 未在摘要给出） | SVTRv2LNConvTwo33 + 3 层 Transformer decoder（8 heads） | SVTRv2 + NRTR 风格 Transformer decoder | PPLCNetV4 + 4 层 TransformerDecoder，2 模型 | ViT-S/16 + 4 层 TransformerDecoder，6 heads |
| 训练数据 | 未公开 | Visual-C3 重建：49,337 正常行 / 5,482 正常测试 / 4,370 假字测试 | IDSynth-1M（100 万渲染图，均衡字符采样） | 未公开 | BabelStone 95,927 字，3 个明体，159,516 图 |
| 目标 | 自动标注字符库的 description sequence | 文本行识别 + 假字检测 | text-to-image 的结构 reward | 产品级 image→IDS | 开源 image→IDS |
| 公开权重 | 无 | 无（只有代码） | 无 | 有 | 有 |

---

## 1. Lin et al., IVCNZ 2025

**他们要做的事**：不是 OCR 系统，而是**自动生成汉字描述序列**，替代人工给字符库/输入法
标注 IDS。论文的 motivation 是：新字加入时，人工写 description sequence 很慢，导致
数据库更新延迟。

**实现方式**：
- 输入是 glyph image，输出是 description sequence。
- 用 Transformer 模型做序列生成。
- 把空间信息分别注入 **stroke dataset** 和 **component dataset**，比较两种表示下
  生成 description sequence 的效果；摘要明确说 stroke + spatial 的组合最好。
- 论文把 structural encoding 的用途列为 input method design、recognition feature、
  database organization/retrieval，但自己不做 recognition 评测。

**关键边界**：
- 这是 sequence-generation / annotation 任务，不是开放词表单字识别。
- 没有公开代码或权重；IEEE 全文当前不可访问，摘要没有给出参数量、词表大小、
  训练集规模、解码约束和具体指标。
- 因此不能把它的数字直接当作 OCR baseline。

## 2. DTRNet, ACM MM 2026

**他们要做的事**：K-12 手写中文文本行识别，同时检测**假字**（字典里不存在的错字）。
不是“给一个生僻字写 IDS”，而是“判断这一行里的字是否合法”。

**实现方式**（来自官方仓库 config 与论文）：
- 输入是整行手写图像，不是单字。
- backbone：`SVTRv2LNConvTwo33`；decoder：`CharWiseVerifyStyleDecoder`，3 层，
  8 heads，FFN 1024。
- text branch 做行级转写；radical branch 为每个字符预测**合法 IDS**，最多 25 token/字。
- 字符词表 3,020；IDS 词表 334；`char_to_ids.txt` 给出 3,020 个字的字典分解。
- 用 `constrained_ctc_decode` / `ids_syntax_max_need` 做 IDS 语法约束；用
  `use_ids_bonus` 和 IGCA 把结构证据反馈给文本识别。
- 假字标 `X`；训练只用正常文本（Visual-C3 重建：49,337 行训练，5,482 正常测试，
  4,370 含假字测试）。

**关键边界**：
- 输出主项是文本行，IDS 是 radical branch 的辅助证据。
- 词表只有 3,020 字，IDS 词表 334；闭集，不能描述词表外的新字。
- 没有公开 checkpoint；只有代码和百度网盘数据链接。

## 3. IDSpect, arXiv 2609.37569

**他们要做的事**：给 text-to-image 模型提供**结构 reward**，让生成的中文字形内部结构
更正确；不是做 OCR 产品。

**实现方式**：
- 输入是 OCR detector 给出的 text crop；输出是 IDS token 序列。
- expert IDS recognizer：SVTRv2 visual encoder + Transformer/NRTR-style decoder，
  自回归预测 IDS。
- IDS 参考来自 Unicode 16.0 BabelStone lexicon，对 GB 18030–2022 覆盖字符递归分解，
  深度上限 10，decoder 词表由 spatial operators + reusable components 构成。
- 训练集 IDSynth-1M：100 万张渲染文本图，字符近似均匀采样，避免“先认常见字再背 IDS”
  的 shortcut；最大解码长度 100。
- 使用时：detector → crops → recognizer 预测 IDS；与目标 IDS 做 semi-global edit
  alignment + NMS + 全局 assignment，算 token F1；再和 semantic OCR reward 加权，
  做 Qwen-Image 的 GRPO。**reward 训练完 recognizer 就被丢弃。**

**关键边界**：
- 没有 standalone OCR accuracy；论文只报告 rendering benchmark 的 Qua./Sem.。
- 没有公开代码、权重或 IDSynth-1M 数据链接。
- 不能直接拿它的 recognizer 当 image-to-IDS baseline。

## 4. GlyphStudio 0.1.0

**他们要做的事**：产品级“单字图 → IDS”，面向外字/生僻字场景。

**实现方式**（从交付包审计）：
- PPLCNetV4Medium backbone + 4 层 `nn.TransformerDecoder`，dim 256。
- 2 个模型 ensemble，beam 5，输出后做等价路径合并/规范化。
- 词表 3,459：3,176 个部件汉字 + 136 个 stroke program + 16 个 operator +
  131 个 parameterized operator。
- 输出是**一层分解（lv1）**，不是递归到 primitive 的 lv0。
- 输入 128×128；模型 `model.pt` / `ensemble_1.pt` 在 `temp/gs/models/ids/`。

**关键边界**：
- 字符准确率高，但 `vs_ids` 上限 0.7551：它写不出参考标签的笔画级语言。
- 训练清单不在包内，曝光未知。
- 这是目前最强的“一层分解”实现，不是开放词表递归描述。

## 5. han2ids v0.5

**他们要做的事**：开源的单字图 → IDS 模型，强调零样本/生僻字。

**实现方式**（checkpoint + 源码）：
- ViT-S/16（`vit_small_patch16_224.augreg_in21k_ft_in1k`）+ 4 层 TransformerDecoder，
  d_model 384，6 heads，224 px，em-box 预处理。
- 词表 10,428：4 个 special + 18 个 operator + 10,402 个字符 + 4 个
  “字符 + variation selector”。
- **字符叶，没有 stroke program**；最大长度 48。
- 训练标签 BabelStone IDS，95,927 字；159,516 张图，3 个明体字族。
- 解码用 operand-stack grammar mask，greedy。

**关键边界**：
- 10,402 字符词表比 GlyphStudio 大，输出更短（平均 2.20 叶 vs 我们的 7.51）。
- 但叶子只能是字符；遇到“不是字”的部件只能退回相近字，不能写 stroke program。
- 公开权重；Ext J 对它 0/4,298 在 BabelStone 中，是真零样本。

---

## 应该放哪里？

**不建议**把上面五段都塞进 Related Work：

1. Related Work 的功能是“定位”，不是“复现”。五段架构细节会让读者以为我们在做 survey，
   也会把“为什么我们的任务不同”埋掉。
2. 其中三篇（Lin、DTRNet、IDSpect）**拿不到权重，也不会出现在结果表里**。给它们
   大段实现细节，审稿人会觉得篇幅分配不对。
3. 真正需要解释的是两个会出现在数字里的系统（GlyphStudio、han2ids），以及一个核心
   事实：它们的输出语言不是同一个层级。

**推荐结构**：

- Related Work 保留现在的两段：
  - classifier OCR：只引 1–2 篇综述；
  - direct IDS：一段话讲清三篇的 goal，加一句“两个公开实现”。
- 在 Related Work 末尾或 Results 开头放**一张 5 行表**（就是本文开头那张，压成 4 列：
  system / output unit / output language / goal & availability）。表格承担“细节”，
  正文不再展开。
- 在 Results 里加一个 **6.1 External systems**（约 0.5 页）：
  - GlyphStudio：一段，解释 lv1 上限；
  - han2ids：一段，解释字符叶/无 stroke program；
  - Lin/DTRNet/IDSpect：各一句“not runnable / not comparable”，脚注给审计文档。
- 五份完整实现细节放 **supplementary / tech report**，不进 17 页正文。

如果审稿人问“为什么不能直接比”，表格里的 output unit / recursion / vocabulary 三列
就是答案；不需要五段模型描述。

## 一句话

**Related Work 讲“他们为什么不是同一个任务”，Results 讲“为什么他们的数字不可直接比”，
完整实现细节放 supplementary。** 目前 14 页，加一张五行表是划算的；加五段文字不划算。
