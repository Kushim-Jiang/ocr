# 与 han2ids v0.5 的对照：两个公开基准把排序翻了过来

日期：2026-11-15
对象：[`mkpoli/han2ids`](https://github.com/mkpoli/han2ids) v0.5（MIT 代码，2026-11-09 起，
2026-11-15 仍在推）
前作：[`docs/2026-11-13-glyphstudio-comparison.md`](./2026-11-13-glyphstudio-comparison.md)
（结构读出判据、检索上限、位置缺陷）。本文的所有数字都可以用 §11 的命令复现。

---

## 0. 一页结论

1. **它不是一个玩具。** 39.2M 参数（ImageNet-21k 预训练 ViT-S/16 + 4 层解码器），
   95,927 字的 BabelStone 标签，3 个明体字族，159,516 张渲染图；自带 leak audit、发布
   bundle、给出字符聚类的 bootstrap 置信区间，还把我的前作对象 GlyphStudio 在同一套图上
   测了（61.92% exact）。这是我见过的同类工作里最讲证据的一个。
2. **两个基准给出相反的排序，而两边都不是在说同一件事。**

   | 基准 | GlyphStudio | han2ids | 本项目 |
   | --- | --: | --: | --: |
   | 它的 clean track（字体渲染、留出字符，exact） | 61.92% | **83.77%** | 未跑 |
   | 本项目 Ext J（代码表渲染、留出字符，`vs_char`） | **96.46%** | 77.53% | 69.8–71.0% |

   原因是**参考答案的方言**，以及（对 IDS 支而言无法核实的）**训练曝光**，不是能力。
   每一个基准都在奖励「输出语言与它的参考答案一致」的那一方。
3. **Ext J 对 han2ids 是真零样本，而且它连答案里那个字都写不出来。** Ext J 的 4,298 个
   字 **0/4,298** 出现在 BabelStone（BabelStone 是 Unicode 16，Ext J 是 Unicode 17 新增），
   也 **0/4,298** 出现在它的输出词表里。它却用**平均 2.20 个叶子**（我们 7.51）
   把 77.53% 的 Ext J 字描述对了。**这是「有限部件 → 无限汉字」目前最硬的实证**，
   而且它比我们高 6–7 个点。
4. **GlyphStudio：unicode 头一定不是零样本，IDS 支未核实。** 它的 Unicode 头是 101,997 类
   闭集，而 101,997 ≈ Unicode 17 全部 CJK 表意字（101,984 个）。一个 10 万类的分类器在
   4,298 个 Unicode 17 才新增的字上拿 99.82%，只能是因为它训练过这些字形。
   **IDS 支（`vs_char` 0.9646）是另一个模型、另一种输出（一层部件分解），包内没有训练清单，
   所以「它也见过」是很合理的推断，但不是测量。** 我 11-13 日报告里「它在词表内」对 IDS 支
   仍只到「可写」这一层（2026-11-19 更正）。
5. **排布这件事，第三方系统第二次给出同样的答案：两个外部 IDS 支都读，我们都不读。**

   | 系统 | orig | swap | keeps |
   | --- | --: | --: | --: |
   | GlyphStudio IDS 支 | 0.800 | 0.245 | **0.000** |
   | han2ids v0.5 | 0.690 | 0.215 | **0.000** |
   | 本项目 `res192_best`（`enc_pos=False`） | 0.710 | 0.000 | **0.715** |
   | 本项目 `pos1_best`（`enc_pos=True`） | 0.675 | 0.075 | 0.000 |

   这不是 GlyphStudio 的怪癖，是两家外部系统的共性：**han2ids 是 DINOv2 ViT-S/14、
   GlyphStudio 是 PPLCNetV4 + 行/列位置嵌入，编码器都自带绝对位置；我们的不是。**
6. **它的 +3.7 点来自「合成字形」增广，而那正是我们 §6.8 在试的方向。** v0.5 相对 v0.4 的
   全部增益，作者归因于「把两张部件图并排/上下拼成 `⿰AB` / `⿱AB` 当训练样本」——
   与我们 `--crop-aug` 的思路同源，但它是**渲染期合成**，无裁剪误差。
7. **要抄的四件事，按收益/成本排序**：① 位置（ViT 或 `--enc-pos`，机制已在两处验证）；
   ② 部件字字母表（10,402 vs 我们 235）；③ 预训练编码器（ImageNet-21k）；
   ④ 渲染期合成字增广。
8. **不要丢的东西**：我们能在**没有对应字符**的地方写笔画程序（Ext J `<UNK>` 0/4,405），
   它的词表是纯字符级、连一个笔画程序都没有；以及我们的规范形判据（`tools/structure.py`）
   比 exact/same-axis 强，它的 expanded sensitivity 得靠 CHISE 外部快照 + 区间才做到。

---

## 1. 它到底是什么（从源码与 checkpoint 读出，不采信 README）

| 项 | 值 | 出处 |
| --- | --- | --- |
| 编码器 | `vit_small_patch16_224.augreg_in21k_ft_in1k`（timm，224 px，patch 16） | `src/han2ids/model.py` |
| 解码器 | `TransformerDecoder` ×4，`d_model` 384，6 heads，`max_len` 48 | 同上 |
| 参数 | **39.2M** | checkpoint 权重计数 |
| 输入 | 224×224 灰度，em box；`--tta` 另试 ink-fit 3%/8%/15% 三种贴合 | `infer.py` |
| 输出词表 | **10,428 = 4 特殊符 + 18 算子 + 10,402 单字 + 4 个「字 + 变体选择符」** | checkpoint `itos` |
| 笔画程序 | **0 个**（tokenizer 支持 `{53}`/`&CDP-..;`/`#(...)`，但发布的 checkpoint 里一个都没有） | 同上 |
| 文法 | operand-stack 掩码，与我们 `tools/grammar_decode.py` 同构；greedy 与 beam5 两种 | `grammar.py` |
| 训练标签 | BabelStone 第一条可用 IDS，95,927 字（97,680 记录中） | `labels.py`、`docs/training.md` |
| 训练图 | 159,516 张（Noto Serif CJK JP / IPAmj Mincho / Jigmo，明体系） | `docs/training.md` |
| 测试 | 8,730 张 / **4,752 留出字符**，发布 83.77% exact | `benchmark/RESULTS.md` |
| 范围 | 明体/宋体；楷体、手写、黑体显式排除 | README |

**它和我们走的是同一条路**：短目标串 + 字符级叶子 + 文法约束 + 小字母表（相对字表而言）。
差别在字母表的**大小**（10,402 vs 235）与**是否有位置**（ViT vs 卷积 patchify）。

### 1.1 一个值得学的工程点：`unified` 读法与「印刷形」

`forms.py` 把「印刷形」折成「统读形」（`鄉` 的变体 鄕 折叠回 鄉），词表里同时保留 4 个
「字 + 变体选择符」token。于是它能区分「这个字在 IPAmj 里是按 鄕 形印的」与「统读是 鄉」。
`--variants` 还能报出 IVD 集合与编号。**这是我们完全没有的能力**，而它只是标签工程。

---

## 2. 曝光审计：Ext J 对三个系统分别是什么

11-13 日报告说了「GlyphStudio 的 unicode 词表覆盖 Ext J 100%」，但那只说明**可写**，
不说明**训练过**。这次把两件事分开量，并把审计做成仓库工具 `tools/exposure_audit.py`。

```
python -m tools.exposure_audit --holdout-labels data_codecharts/labels_extj.jsonl \
  --train-labels data_codecharts/labels.jsonl \
  --inventory temp\h2i_raw\IDS.TXT:unicode-tab \
  --vocab-json temp\gs\models\unicode\metadata.json:vocab \
  --vocab-text temp\gen\s1_vocab.txt
```

```
holdout data_codecharts/labels_extj.jsonl: 4298 distinct characters

  data_codecharts/labels.jsonl                       4298/4298  100.00%  exposure
  temp\h2i_raw\IDS.TXT:unicode-tab                      0/4298    0.00%  exposure
  temp\gs\models\unicode\metadata.json:vocab         4298/4298  100.00%  writability
  temp\gen\s1_vocab.txt                                 0/4298    0.00%  writability
```

四行，四个不同的意思：

1. **`labels.jsonl` 100%** —— 这是 §5.12 的泄漏：Ext J 的行还在训练文件里。工具把它打印出来，
   以后不要再靠人记得。
2. **BabelStone 0%** —— Ext J 是 Unicode 17 新增（BabelStone 是 Unicode 16），
   所以 han2ids **从未见过这些字**。它在 Ext J 上的任何正确回答都是泛化。
3. **GlyphStudio 词表 100%（writability）** —— 它的 101,997 类 ≈ Unicode 17 全部 CJK 表意字
   （实测 101,984 个落在 CJK 区块）。为什么这条要单独标 writability：词表覆盖不等于训练过。
   但见下条。
4. **我们的词表 0%（writability）** —— 235 个 token 里没有 Ext J 的字，与 §4.0 一致：
   我们靠 120 个部件 + 40 个笔画程序写它们。

### 2.1 为什么说 GlyphStudio 的 unicode 头不是零样本（IDS 支未核实）

一个 101,997 类的分类器，在 4,298 个 **Unicode 17 才分配码位**的字上拿到 **99.82%**
（char）。要让 10 万类里每一类都对，没有该类别的训练样本是不可能的。所以它的训练语料
必然覆盖了 Ext J 的字形（大概率来自覆盖 Unicode 17 的字体）。
**这一条是硬结论，但它只对 unicode 头成立。** IDS 支是另一个模型，写的是部件分解；
两者同属一个产品、大概率同一条数据管线，所以「IDS 支也见过」是**很合理的推断，
但不是测量**——包内没有训练清单，无法核实。与此同时，它在
han2ids 的留出字符上只有 61.92% —— 那一批字它没见过。

这一条把 11-13 日报告的 §0.2 从「闭集内数字」升级为「**unicode 头大概率同分布**」；
IDS 支仍标「未核实」。

---

## 3. 同一把尺子上的三方对照

### 3.1 匹配 600 行（同一批图、同一张等价表）

尺子：`Normalizer.with_labels`（lv1 多路径 + 各字标注分解），`vs_char` = 输出是否描述 gold
字符，`vs_ids` = 是否描述 gold 标签。三方都在**前 600 行 Ext J** 上：

| 系统 | 配置 | `vs_char` | `vs_ids` |
| --- | --- | --: | --: |
| GlyphStudio 0.1.0 | 2 模型集成 + beam 5 + 等价路径合并 | **0.9800** | 0.8100 |
| han2ids v0.5 | greedy，em-box，no TTA | 0.7733 | 0.6450 |
| 本项目 `s2k_best` | 128 px，beam 4 | 0.7100 | 0.6583 |
| 本项目 `res192_best` | 192 px，beam 4 | 0.6983 | 0.6550 |

`res192_best` 在这 600 行上**低于** `s2k_best`，是因为这 600 行是 `labels_extj.jsonl` 的**头部**，
而头部切片比全集难 6–10 点（训练报告 §2.4）；`res192` 的 +3 点是在另一批 200 行切片上量的。
两个都列出，不挑好看的。

**读法**：han2ids 比我们高 **+6.3 到 +7.5 点**；GlyphStudio 比我们高 **+27 点**，
但那个数带着 §2.1 的曝光问题。

### 3.2 全量 4,405 行（只有它能跑全量，因为 greedy 很快）

| 系统 | 解码 | `vs_char` | `vs_ids` | exact | 输出合法 IDS |
| --- | --- | --: | --: | --: | --: |
| han2ids v0.5 | greedy + 文法 | **0.7753** | 0.6218 | 0.0129 | **100%** |
| GlyphStudio IDS 支 | 集成 + beam 5 | 0.9646 | 0.7432 | 0.0213 | — |

`exact` 两边都接近 0，因为 Ext J 的标签是**笔画级**（`⿱⿰⿱丶#(T)…`），而两边输出都是
字符级。**这就是为什么 exact 不能用来跨系统比较**——它测的是方言是否相同。

### 3.3 分风格：它不是「明体专用所以崩在台湾/越南形」

| 风格 | n | han2ids `vs_char` | GlyphStudio `vs_char` |
| --- | --: | --: | --: |
| G | 1005 | 0.8020 | 0.9811 |
| V | 991 | 0.7810 | 0.9717 |
| T | 937 | 0.7545 | 0.9605 |
| B | 905 | 0.7812 | 0.9492 |
| S | 260 | 0.6808 | 0.9538 |
| K | 178 | 0.8483 | 0.9607 |
| U | 129 | 0.7209 | 0.9457 |
| **全部** | 4405 | **0.7753** | **0.9646** |

它声称只支持明体/宋体，但 7 个风格之间的差异只有 0.68–0.85，**没有一类崩掉**。
（它的 K 最高 0.85、S 最低 0.68，S 只有 260 行，噪声不小。）所以「范围窄所以数字虚」
这个解释不成立——它在自己不承诺的风格上依然工作。

---

## 4. 它比我们高的 6–7 点，来自什么

同一批 600 行上的四个可归因差异（全部来自 checkpoint 与源码，非推测）：

| 维度 | GlyphStudio | han2ids v0.5 | 本项目 `res192_best` |
| --- | --: | --: | --: |
| 参数 | 19.7M（×2 集成） | **39.2M** | 8.1M |
| 编码器 | PPLCNetV4（自训） | **ViT-S/16，ImageNet-21k 预训练** | 自训 ViT，192 px |
| 输出词表 | 3,459 | **10,428** | 235 |
| 输出叶子数（Ext J 实测） | 2.53 | **2.20** | 7.51（标签） |
| 输入 | 128 | 224 | 192 |
| TTA | 无 | 4 种贴合（benchmark 里关掉） | 无 |

所以 han2ids 的优势是**四件事叠起来**：4.8× 参数、ImageNet 预训练、43× 大的字母表、
更短的答案。**不是单一机制**，不能像 11-13 日报告那样把 GlyphStudio 的差距归给一件事。
这一点要在结论里说清楚。

### 4.1 复杂度曲线：它随部件数缓慢退化，我们是平的

600 行，`vs_char`：

| gold 叶子数 | n | 本项目 | GlyphStudio | han2ids |
| --- | --: | --: | --: | --: |
| 2 | 12 | 0.583 | 0.917 | 0.583 |
| 3 | 43 | 0.698 | 1.000 | 0.791 |
| 4 | 75 | 0.693 | 0.960 | 0.747 |
| 5 | 106 | 0.783 | 0.991 | 0.868 |
| 6 | 108 | 0.759 | 0.991 | 0.778 |
| 7 | 90 | 0.722 | 0.967 | 0.789 |
| 8 | 58 | 0.724 | 0.983 | 0.793 |
| 9 | 37 | 0.703 | 1.000 | 0.703 |
| 10+ | 71 | 0.549 | 0.972 | 0.676 |
| **全部** | 600 | 0.710 | 0.980 | 0.773 |

11-13 日报告说「它复利，我们整条的」。han2ids 补上了第三种形状：**它也随部件数退化，
但起点高、退化缓**（0.58→0.68，n 小，不算显著）。所以那句话要收窄为：
**我们的失效不是逐部件复利；外部两家的形状都更像复利，但它们的起点高得多。**

---

## 5. 结构读出：第三方系统第二次给出同样的答案

同一批 200 对（`temp/gs/perm2`：Ext J 中根为 `⿰`/`⿱` 的前 200 个样本，左右/上下两半按
画布中线互换，像素与尺度不动）：

| 系统 | orig | swap | keeps |
| --- | --: | --: | --: |
| GlyphStudio IDS 支 | 0.800 | 0.245 | **0.000** |
| han2ids v0.5 | 0.690 | 0.215 | **0.000** |
| 本项目 `res192_best` | 0.710 | 0.000 | **0.715** |
| 本项目 `pos1_best` | 0.675 | 0.075 | 0.000 |

- **两个外部系统的 `keeps` 都是 0**：交换后的图，它们一次也没复述原结构。
- **我们的 `keeps` 是 0.715**，与它自己的 `orig` 0.710 几乎相等——编辑根本没进答案。
- `swap` 双方都是 0.21–0.25，不是很高（交换后的结构常常不是合法汉字，模型会去猜一个
  相近的字），但**这两个数不是 0**，而我们是 0。

机制解释（11-13 日报告 §5）：`res192_best` 是 `enc_pos=False`，卷积 patchify + 无位置嵌入
= token 集合；han2ids 用的是 `vit_small_patch16_224`，**ViT 的位置嵌入是架构的一部分，
想关都关不掉**。两个外部系统都天然带位置，只有我们把它当成了可选项。

**结论不变，但证据从一处变成两处**：把 `--enc-pos` 打开不是我为了自证而提的假设，
是「凡是能读排布的系统都有位置」这个一致事实。

---

## 6. 交叉验证：它自己的「expanded sensitivity」也说明 exact 不公平

它的 RESULTS 里有两列值得单独引：

| 系统 | exact | same-axis | expanded（下界–上界） |
| --- | --: | --: | --: |
| han2ids v0.5 | 83.77% | 84.07% | 85.98–91.95% |
| GlyphStudio 0.1.0 | 61.92% | 62.53% | **81.64–92.53%** |

一旦允许「用 CHISE 字典把部件展开后再比」，**GlyphStudio 从 61.92% 跳到 81.6–92.5%**，
两家的差距从 22 点缩到 4.3 点（下界），而在 181 张人工复核样本上这个差是 6.0 点、
区间 **−3.33 到 15.50 点**——**不显著**。

这和 11-13 日报告的核心论点完全一致：**raw exact 在跨方言比较里测的是记法，不是能力**。
它用「外部 CHISE 快照 + 区间」，我们用「`tools/structure.py` 的确定性规范形」，
两条独立路线得到同一个结论。

（顺带：他们记录的 GlyphStudio expanded 上界 92.53% 与我们在 Ext J 上按规范形算的
96.46% 是同一量级，说明两边的判据没有系统性偏差。）

---

## 7. 值得抄的四件事

| # | 事项 | 它的证据 | 我们的状态 |
| --- | --- | --- | --- |
| **1** | **位置** | ViT 自带位置嵌入，`keeps=0`；我们的 `pos1_best` 打开后 `keeps` 0.715→0.000 | 有开关，默认关；当前最好模型是关的 |
| **2** | **部件字字母表（10,402）** | 2.20 叶子写出 77.5% 的零样本 Ext J 字 | 235 token（120 部件 + 40 笔画程序） |
| **3** | **ImageNet 预训练编码器** | ViT-S/16 `augreg_in21k_ft_in1k`，39.2M | 从零训练，8.1M |
| **4** | **渲染期合成字增广** | v0.5 的全部 +3.7 点归因于「`⿰AB`/`⿱AB` 合成样本」 | `--crop-aug` 是裁剪版，未验证 |

第 4 条对我们的意义最大：训练报告 §6.8 已经把「部件裁剪增广」列为下一步，而 han2ids
用**渲染期合成**拿到了可引用的 +3.7 点（区间 3.09–4.33）。它的做法比裁剪干净：
部件图本身就是该字体渲染的，合成就没有裁剪误差。

---

## 8. 不要丢的东西

1. **笔画程序叶子。** 它的词表里 `#(...)` 是 0 个，纯字符级。所以当需要的部件**不是字**
   时它写不出来（只能退回一个相近的字）。我们 Ext J `<UNK>` 0/4,405、文法可达 1.0000
   （训练报告 §4.0、§9.5）。这是「开放词表」与「大闭集」的区别，也是我们的立论。
2. **规范形判据。** 双方独立收敛到同一件事（它的 same-axis + CHISE 展开 ≈ 我们的
   `Normalizer`），但我们的是**确定性全函数、2.0 ms/例**，不需要外部快照与区间。
   这个优势不要为了对齐别人的口径丢掉。
3. **它没做、我们也该考虑的**：它的 `--variants` 会报 IVD 集合与变体编号（§1.1），
   我们连「印刷形 vs 统读形」都没分开。

---

## 9. 更新后的优先级（取代 11-13 日报告 §7）

| 优先 | 动作 | 依据 | 成本 |
| --- | --- | --- | --- |
| **1** | `--enc-pos` 开回 192 px 重训，**判据用结构读出** | 两个外部系统的 `keeps` 都是 0；`pos1_best` 0.715→0.000 | 一次训练 |
| **2** | 叶子字母表 235 → 数千部件字（笔画程序兜底） | han2ids 10,402 字母表 + 2.20 叶子 = 零样本 77.5% | 改标签生成 + 一次训练 |
| **3** | 渲染期合成字增广 | 它 +3.7 点（CI 3.09–4.33）；比裁剪增广干净 | 中 |
| **4** | 换预训练编码器（ImageNet ViT-S 或更大） | 4.8× 参数 + 预训练是它 6–7 点优势的一部分 | 大（换架构） |
| 5 | 检索路线 | 上限 0.9950（11-13 日报告 §6），不投 | — |

1 与 2 互不重叠，可以并行；3 是 1、2 之外的独立增量；4 只有在 1–3 之后仍有差距时才值得。

---

## 10. 这次对照也暴露了本项目的一个方法问题

前作把「GlyphStudio 强」归因于**两件事**：曝光（字在词表里）与方言（它写字符级）。
现在有了第三方，可以看到这个归因**不完整**：

- 在 Ext J 上 GlyphStudio 96.5%、han2ids 77.5%，差 19 点；而在 han2ids 自己的留出字符上
  两家是 61.9% vs 83.8%，**反过来差 22 点**。
- 所以「谁更强」这个问题在**没有固定参考方言与曝光**之前没有答案。
- 唯一两边都无法作弊的量是**反事实排布**（§5）：交换后的结构在任何一个训练集里都不存在。
  在那上面，两个外部系统一致地读排布，我们一致地不读。

**建议：以后对外只报两个数——规范形下的 `vs_char`（并注明曝光审计结果），以及结构读出。**
raw exact 与单一基准的排名都不要单独引用。

---

## 11. 复现

```powershell
# 1) 拿 checkpoint（135 MB）与 BabelStone 标签
gh release download v0.5.0 -R mkpoli/han2ids -p "han2ids-v0.5.pt" -D temp\h2i_ckpt
#    src 包（API 取，仓库 clone 较慢）：temp\h2i_src\han2ids\*
#    data\IDS.TXT -> temp\h2i_raw\IDS.TXT
.venv\Scripts\python.exe -m pip install timm

# 2) 曝光审计（仓库工具，新增）
.venv\Scripts\python.exe -m tools.exposure_audit `
  --train-labels data_codecharts/labels.jsonl `
  --inventory temp\h2i_raw\IDS.TXT:unicode-tab `
  --vocab-json temp\gs\models\unicode\metadata.json:vocab `
  --vocab-text temp\gen\s1_vocab.txt

# 3) han2ids 在 Ext J 全量（greedy，约 6 min / 4405 张，RTX 4060 Ti）
.venv\Scripts\python.exe temp\gs2\eval_han2ids.py --batch-size 16 --dump temp\gs2\h2i_extj_full.json

# 4) 三方匹配表 + 分风格
.venv\Scripts\python.exe temp\gs2\three_way.py
.venv\Scripts\python.exe temp\gs2\eval_ours600.py     # res192_best，同一批 600 行

# 5) 结构读出（同一批 200 对）
.venv\Scripts\python.exe temp\gs2\eval_perm_h2i.py --dump temp\gs2\h2i_perm.json
.venv\Scripts\python.exe -m tools.structure_readout --ckpt temp\gen\res192_best.pt --n 200

# 6) 参数 / 词表 / 输出长度 / 复杂度曲线
.venv\Scripts\python.exe temp\gs2\profile.py

# 7) 新工具的单元测试
.venv\Scripts\python.exe -m pytest tests\test_exposure_audit.py tests\test_structure_readout.py -q
```

## 12. 局限

1. **没有复现它的 83.77%。** 那需要它的 clean bundle 与三套字体重渲染 8,730 张图，
   本次未做；本文引用的是它发布的数字（它公开了 bundle、逐图预测与 bootstrap 区间，
   透明度高于同类）。
2. **han2ids 在 Ext J 上的 77.53% 只用了 em-box、无 TTA、greedy**，这是它 benchmark 的
   配置（`--no-tta`）。它的 CLI 默认开 4 种贴合 TTA，实际使用会更高，但那个数字不可比。
3. **`keeps` 的解释有前提**：交换后的结构必须与任何字的字典路径不同，`keeps` 才有意义。
   `perm2` 只取根为 `⿰`/`⿱` 的样本，且 `same_glyph` 会把「换个写法但同一个字」判为命中——
   如果一个字恰好等于它交换后的结构（极罕见，未量化），会污染 `keeps`。三方同批同判据，
   相对比较不受影响。
4. **曝光审计只到「字符是否出现在某个清单里」**，不证明字形被训练过。§2.1 里
   「10 万类 + 99.8% → 必然有该类训练样本」这条推断**只对 unicode 头成立**；
   IDS 支没有任何包内证据，只能标「未核实」。
5. Ext J 与它的 4,752 留出字符是**不同的人群**（Ext J 全是 Unicode 17 新增的罕见字），
   两个基准的分数不能横向相加或相减。
