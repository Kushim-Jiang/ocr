# 图片→IDS 全景检索：五个系统，五种方言，没有可比性

日期：2026-11-16
范围：**只统计「单字图像 → IDS 字符串」的系统**。IDS 引导的 OCR（CCR-CLIP、STG-CLIP-RVM、
MSA²、Hi-GITA、STAR、RSST、RAN/DenseRAN 等）与 IDS→图像（IF-Font 等）**不在本文范围**，
理由见 §1.2。
前作：[`2026-11-13-glyphstudio-comparison.md`](./2026-11-13-glyphstudio-comparison.md)、
[`2026-11-15-han2ids-comparison.md`](./2026-11-15-han2ids-comparison.md)。

---

## 0. 一页结论

1. **同类系统一共只找到 4 个（含本项目 5 个实现）**，其中 2 个有公开权重。没有第 6 个：
   我在 GitHub（12 组查询 + 代码检索）、arXiv/OpenAlex/Semantic Scholar 上都找过，
   「图片→IDS」是一个**小而真**的领域，不是热门方向。
2. **声明的覆盖范围相差 100 倍。** `ocr_ids` 自己写的范围是「根为 ⿰⿱⿲⿳ 且所有子节点
   都是叶部件」；在 Ext J 上这只占 **58/4405 = 1.3%**。**严格一层**的模型占 **1.5%**。
   而我们的语言能写 **100%**。所以任何人拿一个「图片→IDS 准确率」跟我们的 Ext J 数字并排，
   除非同时报出这个比例，否则是无效比较。
3. **最重要的新发现：`vs_ids ≈ vs_char × 方言匹配率`。** 把它算出来之后，剩下的误差
   大部分不是识别，是记法：

   | 系统 | `vs_char` | `vs_ids` | 自己方言的上限 | **占上限** |
   | --- | --: | --: | --: | --: |
   | GlyphStudio IDS 支 | 0.9646 | 0.7432 | 0.7551 | **98.4%** |
   | han2ids v0.5 | 0.7753 | 0.6218 | 0.7551 | 82.4% |
   | 本项目 `res192_best` | 0.6983 | 0.6550 | **1.0000**（我们写标签自己的语言） | **65.5%** |

   **GlyphStudio 的 IDS 支在它自己的方言里已经饱和**（98.4%）。它剩下的 24.3 点
   **全部**是「字符级记法 ≠ 笔画级标签」。而我们是三个里**唯一一个上限 100% 却只用到 65%** 的
   ——因为我们在做最难的那件事。
4. **位置缺陷是这个领域的公认问题，不是我方自证。** IVCNZ 2025 那篇
   *Transformer-Based Approaches to Description Sequence Generation for Chinese Characters*
   的摘要原话：「existing automated models … **lack the ability to learn the spatial positions
   and structural relationships** of components within a glyph, thus making predictions prone to
   errors when dealing with complex characters」。它的解法是把空间信息同时加进笔画集与部件集。
   这与我 11-13 日做的「交换半幅」判据结论一致，且它发现**笔画集**上收益最大。
5. **没有任何公开的「图片→IDS」基准。** 唯一带 IDS 字符串指标的是 CDF/CDC 的自建集
   （DACC 68.4%/94.6%，400k 正确 + 11.4k 错字），数据不公开、任务也不同（错字纠正）。
   所以**在 Ext J 上报一个 IDS 准确率，不存在可直接引用的对照数字**——这既是我们的机会，
   也是必须自己做曝光审计与常识基线的原因。
6. **对优先级的影响：不变，但理由变强了。** ① 位置（IVCNZ 独立确认 + 我们的交换判据）；
   ② 部件字字母表（ocr_ids 用 224px+DINOv2+36 万图只做 4 种扁平结构，说明这个方向的
   瓶颈不是算力而是**结构覆盖**）；③ 我们唯一不可替代的资产是**能写标签自己的语言**。

---

## 1. 范围界定（为什么排除了另外三类）

### 1.1 只收「单字图像 → IDS 字符串」

判据：输入是字形图像，输出是一串 IDS（含算子与部件），正确性由**描述的等价性**判定，
而不是由「答案等于哪个字符」判定。

### 1.2 排除的三类及原因

| 类别 | 代表 | 为什么排除 |
| --- | --- | --- |
| **IDS 引导的 OCR**（图像→字符） | CCR-CLIP/`FudanOCR image-ids-CTR`（ICCV 2023）、STG-CLIP-RVM（83.06% ICDAR2013 零样本）、MSA²（ICCV 2025）、Hi-GITA、GL-HPN、LG-CCR、Entropy-Aware | 输出是**字符**，IDS 只是对齐用的中间语义或检索键。它们的排行榜口径是 ICDAR2013/CASIA 的字符准确率，与「描述得对不对」不是同一个量。 |
| **ID 树等价物但以分类评测** | RAN/DenseRAN（ICME 2018/ICFHR 2018）、STAR（IJCNN 2023）、RSST（ML 2023） | 输出的是**部件树**（位置+部件），语义上等价于 IDS，但评测一律渲染回字符算分类准确率。它们是「结构」的正统学术路线，但**不产出可读 IDS**，且没有 Ext J 这种开放字形评测。 |
| **IDS → 图像** | IF-Font（NeurIPS 2024）、IDSpect（arXiv 2609.37569，IDSpect 的 IDS 识别器是奖励信号）、Diff-Font、SGCE-Font、SFGN | 方向相反。IDSpect 里那个「专家 IDS 识别器」属于本文范围，但它没有单独发表指标。 |

---

## 2. 全景表：4 个「图片→IDS」系统

| | **本项目** | **GlyphStudio 0.1.0** | **han2ids v0.5** | **ocr_ids** |
| --- | --- | --- | --- | --- |
| 编码器 | 自训 ViT，192 px，patch 4 | PPLCNetV4 | `vit_small_patch16_224.augreg_in21k_ft_in1k` | `vit_small_patch14_dinov2.lvd142m` |
| 解码器 | 3 层 × 256，8 heads | 4 层 × 256 | 4 层 × 384，6 heads | 6 层 × 384，6 heads |
| 参数 | **8.1M** | 19.7M（×2 集成） | **39.2M** | 未发布 |
| 输入 | 192×192 | 128×128 | 224×224 em box（+3 种贴合 TTA） | 224×224（颜色无关预处理） |
| **叶子类型** | **笔画程序** `#(S)` `#(-丿乀)` | 部件字（3,176） | 部件字（10,402）+ 变体选择符 | 部件字（CJKVI 词表） |
| 词表 | **235**（120 部件 + 40 笔画 + 16 算子 + 参数） | 3,459 | 10,428 | 未发布 |
| 递归深度 | 任意（到笔画） | 一层（lv1） | 到 48 token | **1 层** |
| 算子 | 16 | 16 | 18 | **4**（⿰⿱⿲⿳） |
| 标签源 | 自建（lv0 递归到原始件，269,219 图） | 未文档化 | BabelStone 第一条可用，95,927 字 | CJKVI IDS，87,725 条 |
| 训练数据 | 255,271 图 / 96,477 字 | 未文档化 | 159,516 图 / 95,927 字 | 373,648 图 / 30,092 字（18 Noto face） |
| 开放词表 | **是**（Ext J `<UNK>` 0/4,405） | 闭集 101,997（字符头） | 闭集 10,402 | 闭集 |
| 权重 | 本地 | 随交付 | 135 MB，公开 | **未发布** |
| 可跑 Ext J | ✅ | ✅ | ✅ | ❌（范围 1.3%，无语义） |

### 2.1 学术侧（有 IDS 字符串输出、无公开权重）

| 工作 | 输出 | 数据 | 数字 |
| --- | --- | --- | --- |
| **CDF / CDC**（arXiv 2307.16253；Pattern Recognition 2024） | IDS 串 + 部件计数 + 理想字 | 自建：40 万正确 + 1.14 万错字 | **DACC** 94.6%（正确集）/ 68.4%（错字集）；IACC top-1 69.0% |
| **TAN**（IEEE TMM 2022） | 部件树（IDS 等价） | HCCEC 错字集 | 未见公开复核 |
| **IVCNZ 2025** *Transformer-Based…Description Sequence Generation* | IDS 串 | 笔画集 + 部件集 | 无数值（IEEE 闭源，无 OA PDF）；**摘要确认「位置/结构关系」是现有模型的通病** |
| **IDSpect**（arXiv 2609.37569） | IDS 串（作为 RL 奖励） | 渲染文本区域 | 摘要无具体数 |
| **DTRNet**（ACM MM 2026 Oral） | 文本行 + 每字 IDS | Visual-C3 重构：49,337 训练 / 4,370 假字测试行 | 未取到表格值 |
| **Two-stage decomposition network**（PR 2026） | IDS 分解 | 同上族 | 仅元数据 |

---

## 3. 关键发现一：声明的覆盖范围相差 100 倍

`tools/scope_coverage.py`（本次新增）把这件事变成可运行的测量：

```
python -m tools.scope_coverage --labels data_codecharts/labels_extj.jsonl
```

```
labels_extj.jsonl: 4405 rows
  parseable as a prefix IDS tree                 4405  100.0%
  flat ⿰⿱⿲⿳ with terminal children                 58    1.3%  ='ocr_ids' 声明的范围
  depth 1 under any operator                       68    1.5%  =严格一层模型
  depth <= 2                                      380    8.6%
  depth <= 3                                     1313   29.8%
  depth <= 4                                     2773   63.0%
  every leaf a single character                   764   17.3%  =字符词表能字面写出的标签
```

读法：

- **`ocr_ids` 在 Ext J 上只能覆盖 1.3%。** 它的 README 明确「包围结构、嵌套结构…超出
  当前范围，应该拒识」，代码 `structure_scope.py` 就是这条规则的实现。它做得对不对
  在 Ext J 上**无法回答**——1.3% 的 58 行连置信区间都算不出来。
- **严格一层（任何算子）只有 1.5%。** 所以「用一层分解描述汉字」这个假设在 Ext J 上
  根本不成立：Ext J 里 6.0% 的字连**字典自己的 lv1 路径**都是嵌套的。
- **只有 17.3% 的标签是用纯字符叶写成的。** 剩下 82.7% 必须用笔画程序，或者用
  「等价的字符级写法」蒙。**这就是为什么 `exact` 在这些系统上都接近 0，也是为什么
  必须有规范形判据。**

---

## 4. 关键发现二：`vs_ids ≈ vs_char × 方言匹配率`

### 4.1 先量出方言匹配率

`temp/gs2/dialect_ceiling.py`：

| 量 | 值 |
| --- | ---: |
| gold **字符** vs gold **标签**，只用 lv1 字典规则 | **0.7571**（108 行不可判定） |
| 同上，加上各字的标注分解（`Normalizer.with_labels`） | **0.9753**（109 行不可判定） |
| 字典里 gold 字的 lv1 路径本身等价于 gold 标签 | **0.7551** |

**0.7551 就是任何字符级写手的硬上限**（假设它 100% 认得字、且完全按字典写）。
0.9753 是三种方言在同一把尺子上相遇的地方，也就是跨系统比较必须用的尺子。

### 4.2 于是每个系统的剩余误差可以分解

| 系统 | `vs_char` | 期望 `vs_ids` = char × 0.755 | 实测 `vs_ids` | **占自己方言上限** |
| --- | --: | --: | --: | --: |
| GlyphStudio IDS 支 | 0.9646 | 0.728 | **0.7432** | **98.4%** |
| han2ids v0.5 | 0.7753 | 0.585 | **0.6218** | 82.4% |
| 本项目 `res192_best` | 0.6983 | — | 0.6550 | 65.5% |

三点结论：

1. **GlyphStudio 的 IDS 支已经饱和。** 98.4% —— 它的 IDS 分支几乎没有改进空间，
   剩下的 24.3 点**全是方言**：它写的是字典路径，标签写的是笔画程序。
   换句话说，**在「认字」这件事上它已经做到了 96.5%，而在「描述」这件事上它被自己的
   输出语言锁死了。**
2. **han2ids 还有约 18% 的余量**，那个余量是「认得字但写错分解」。
3. **我们是唯一一个上限 100% 却只用掉 65% 的系统。** 这是诚实且重要的一条：
   我们的输出语言能写标签自己的语言，所以**没有方言借口**，65% 就是 65%。
   这也是为什么我们不能用「口径不同」来解释与外部系统的差距——**我们的差距是真实的**。

### 4.3 这条同时解释了 11-15 日报告的「排序翻转」

- 在 han2ids 的基准上：exact 计分，两家的方言都与 BabelStone 字符级标签**同族**，
  于是 GlyphStudio 的 96.5% 认字率只能兑现 61.9%——被 0.755 的方言系数吃掉。
- 在 Ext J 规范形上：乘法被解开了，GlyphStudio 兑回 74.3%，而 han2ids 因为认字率只有
  77.5% 落在后面。

**同一个模型，两个基准，差 22 点，全部由「参考答案用哪种方言」决定。** 这不是偶然，
是 §4.1 那个 0.755 系数的直接后果。

---

## 5. 关键发现三：位置缺陷是领域共识

IVCNZ 2025（Lin, Wang, Hung）摘要原文：

> Although existing automated models are able to generate description sequences from glyph
> images, **most of them lack the ability to learn the spatial positions and structural
> relationships of components within a glyph**, thus making predictions prone to errors when
> dealing with complex characters. […] the integration of spatial information within the
> **stroke dataset** achieves the most favorable performance.

三条独立证据收在同一处：

| 来源 | 证据 |
| --- | --- |
| IVCNZ 2025（学术） | 明确点出「空间位置与结构关系」是通病；加空间信息到**笔画集**收益最大 |
| 我们的交换半幅判据 | `res192_best`（`enc_pos=False`）`keeps=0.715`；`pos1_best`（`enc_pos=True`）`keeps=0.000` |
| 两个外部实现 | GlyphStudio `keeps=0.000`、han2ids `keeps=0.000`；两者的编码器都天然带位置 |

**注意 IVCNZ 那句「笔画集收益最大」与我们的语言选择一致**：我们本来就把叶子放在笔画级。
它说明「位置」与「笔画级叶子」不是两个独立改进，而是**互相需要**的——笔画级标签只有在
模型读得出位置时才有意义（否则 `#(S)` 与 `#(H)` 在哪儿都一样）。

---

## 6. 关键发现四：没有公开的「图片→IDS」基准

| 候选 | 是否是「图片→IDS」基准 | 问题 |
| --- | --- | --- |
| CDF/CDC 自建集 | **是** | 不公开；任务是错字纠正（11.4k 错字 + 40 万正确），指标 DACC/CR/IACC 与我们的口径不同 |
| han2ids clean track | 部分是 | exact 对字符级 vs 字符级，**对笔画级参考一律判错**（§4.1） |
| Visual-C3 | 否 | 字符级标注，IDS 只是查表词表 |
| ACCID / ACCP | 否 | 部首类别/位置，不是 IDS 串 |
| Ext J（本项目） | 部分是 | 笔画级标签 + 规范形判据，但**只有我们在用** |
| `ocr_ids` 抽测 | 否 | 20 张图，作者自己写明「不能当作正式精度」 |

**因此：任何「图片→IDS 准确率」的跨系统比较，都必须同时报告
（a）覆盖范围（§3）、（b）方言系数（§4.1）、（c）曝光审计（`tools/exposure_audit.py`）。
三者缺一，数字就不能并排。** 这已经写成两个仓库工具，不用靠人记。

---

## 7. 我们在这张图里的位置

| 维度 | 我们的位置 |
| --- | --- |
| **输出语言** | **唯一一个笔画级、开放词表的实现**。Ext J `<UNK>` 0/4,405、文法可达 4,405/4,405。外部两个都是字符级闭集。 |
| **覆盖范围** | **唯一能写 100% 的**（外部：GlyphStudio 一层 75.5% 上限，han2ids 同，ocr_ids 1.3%）。 |
| **模型规模** | 最小：8.1M vs 19.7M / 39.2M。 |
| **方言上限的利用** | 最差：65.5%。这是真实的差距，没有口径可以解释。 |
| **位置** | 有开关、但当前最好模型是关的。外部两个都开。 |
| **评测严谨度** | 中上：有规范形判据、曝光审计、反事实判据；但没有 bootstrap 区间（han2ids 有）。 |

---

## 8. 建议（相对 11-15 日报告的调整）

| 优先 | 动作 | 新增依据 |
| --- | --- | --- |
| **1** | `--enc-pos` 开回 192 px 重训，判据 = 结构读出 + Ext J `vs_ids` | IVCNZ 2025 独立确认；我们 65.5% 的上限利用率是三个里最低的，而位置是**不需要**改方言就能拿到的点 |
| **2** | 叶子字母表 235 → 数千部件字（笔画兜底） | 见下 |
| **3** | 渲染期合成字增广 | han2ids +3.7 点（CI 3.09–4.33） |
| **4** | 补 bootstrap 区间 | han2ids 的做法可照搬；我们所有「+3 点」结论都缺区间（200 行 1σ≈3.5 点） |
| — | 换更大预训练编码器 | 降级：8.1M 已经拿到 65.5%，先榨干结构改动再上参数 |

**第 2 条要重新论证一次。** 之前的理由是「短目标串 → 少复利」，但 11-15 日实测把
`p^n` 否掉了。新的理由是 §4.2：我们的上限是 100%（因为我们写标签的语言），
所以**问题不是方言，是 35% 的失配**。而 IVCNZ 2025 说「笔画集 + 空间信息」收益最大，
han2ids 说「部件字 + 位置」能到 77.5% 零样本。

那么真正的选择是：**留在笔画级（保持 100% 上限 + 开放词表）还是迁到部件字段（换取更短的
答案、但上限掉到 75.5%）？** 我的判断是**留在笔画级**，因为它:
- 是唯一能做到「字典里没有的字也能描述」的方案（§1 的立论）；
- IVCNZ 2025 的实证支持笔画集 + 空间；
- 迁到字符级等于把上限从 100% 自愿降到 75.5%，去换一个外部系统已经饱和到 98.4% 的赛道。

**所以第 2 条改写为：保持笔画级叶子，但把「部件字的字表」从 120 扩到数千，作为
叶子的一种**（与笔画程序并列，模型自己选）。这样上限仍是 100%，而常见部件可以用一步写完。

---

## 9. 复现

```powershell
# 1) 覆盖范围（新工具，纯 CPU）
.venv\Scripts\python.exe -m tools.scope_coverage --labels data_codecharts/labels_extj.jsonl

# 2) 方言上限与「上限利用率」
.venv\Scripts\python.exe temp\gs2\dialect_ceiling.py

# 3) 曝光审计（替代人工检查）
.venv\Scripts\python.exe -m tools.exposure_audit `
  --train-labels data_codecharts/labels.jsonl `
  --inventory temp\h2i_raw\IDS.TXT:unicode-tab `
  --vocab-json temp\gs\models\unicode\metadata.json:vocab `
  --vocab-text temp\gen\s1_vocab.txt

# 4) 结构读出（反事实判据）
.venv\Scripts\python.exe -m tools.structure_readout --ckpt temp\gen\res192_best.pt --n 200
.venv\Scripts\python.exe temp\gs2\eval_perm_h2i.py     # han2ids 同批

# 5) 新工具的测试
.venv\Scripts\python.exe -m pytest tests\test_scope_coverage.py tests\test_exposure_audit.py `
  tests\test_structure_readout.py -q
```

## 10. 局限

1. **检索不是穷尽的。** GitHub 12 组查询 + 代码检索（`⿰` 在 Python 文件中）、
   arXiv/OpenAlex/Semantic Scholar。可能漏掉未用英文/中日文关键词命名的工作，
   尤其是中文硕士论文与国内竞赛（如 HUST 甲骨文破译）。
2. **`ocr_ids` 没有权重，未实测。** 它的能力描述来自 README 与代码（`structure_scope.py`、
   `TRAINING_REPORT_2026-07-16.md`）；20/20 与 18/20 是作者的小样本抽测，作者自己声明
   不是正式精度。
3. **CDF/TAN 等的数字来自论文摘要与二手页面**，我未取到原始表格（CDF 的 DACC 68.4/94.6
   已交叉核对 ar5iv HTML；其余标注「未验证」）。
4. **§4.2 的乘法模型是近似**：`vs_ids ≈ vs_char × 0.755` 假设「认得字就按字典写」。
   实测三家都略高于预测（+1.5、+3.7、—），说明模型有时会写出字典以外的等价形式。
   它适合用来判断「误差大致在哪」，不适合当精确预测。
5. **方言系数 0.755 依赖 lv1 字典**（`ids/ids_lv1.txt`，CHISE 系）。换字典会变；
   所以这个数字要连同字典来源一起引用。
