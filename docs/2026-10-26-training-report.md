# IDS OCR 训练报告

**日期**：2026-10-26（结论于 2026-10-27 用统一口径重测后修订，见 §0、§2.4、§6.1；
2026-10-29 再次修订：新增 §2.5「两种金标都不是准确率」与 §6.5「错误分类」）
**范围**：图像 → 模型生成 IDS 串（生成式路线）的结构、训练方法、实测效果、已知缺陷与下一步。
**替代**：[`2026-10-26-status-report.md`](./2026-10-26-status-report.md) 的结论部分已过时（那份写于当天上午，当时还没找到下面第 6 节的杠杆），但其第 3 节的非神经网络路线实测仍然有效。
**长历史**：[`../HISTORY.md`](../HISTORY.md)，本文只保留可操作的部分。

---

## 0. 一页结论

1. **当前最好模型 `s2k`：1024 token（128px, patch 4, 1 stage, widths 256）、8.1M 参数、26 epoch。**
   在**全部 4,405 张 Ext J**、beam 4、两种金标口径下同时是最好的：

   | 模型 | token | 参数 | epoch | gly_raw | gly_rt | beam4_raw | beam4_rt |
   | ---- | ----- | ---- | ----- | ------- | ------ | --------- | -------- |
   | `night1` | 4 | 52.5M | 58 | 0.6068 | 0.7743 | 0.6928 | 0.8908 |
   | `s3` | 16 | 25.0M | 12 | 0.6041 | 0.7757 | 0.6981 | 0.8988 |
   | `s1` | 256 | 8.1M | 4 | 0.5557 | 0.7106 | 0.6624 | 0.8490 |
   | **`s2k`** | **1024** | **8.1M** | **26** | **0.6518** | **0.8440** | **0.7276** | **0.9446** |

   `s2k` 比此前最好成绩高 **+4.5 点（raw）/ +7.0 点（rt）**；beam-4 下只剩 **10.1 点** 的排序空间。

2. **上一个版本的本文第 1 条结论（「256 token 用 4 个 epoch 就超过 4 token 的 58 个 epoch」）已作废。**
   它同时踩了两个度量陷阱（§2.4）：拿 `s1` 的**往返口径**数字去比 `night1` 的**原始口径**数字，
   而且两者都来自 `labels_extj.jsonl` **未打乱的前 200 行**，该子集比全集难 6～10 点。
   在全集上、同口径下，`s1` epoch 4 实际**低于** `night1` epoch 58（0.7106 vs 0.7743 rt）。
   **教训：跨模型比较必须同口径、同子集、且用全集。**

3. **token 数仍然有效，但它的作用不是「更快」，而是「更高」。**
   1024 token 到 epoch 5 才追平 `s1` 的最好成绩（0.6350 vs 0.6050，训练器口径），
   但上限高了 19 点（0.7950 vs 0.6050，训练器口径）。所以它是**容量杠杆**，不是**收敛速度杠杆**。
   本次无法把「1024 token」与「128px 更多像素」分离，两者被同一个改动一起换掉了（§9.4）。

4. **度量的坑比模型的坑更致命**。已确认四个独立陷阱：字符串往返的 **0.7675 硬上限**（§2.2）、
   **金标往返 vs 原始**相差最多 15 点（§2.4）、**未打乱 head-200 子集**偏难 6～10 点（§2.4），
   以及 **`raw` 与 `rt` 都不是准确率**（§2.5）：Ext J 有 **8.7%** 的标签在任何模型下都无法
   `same_glyph` 命中，而 `rt` 口径又过度接受。
   正确的对外口径是 **`either` = `same_glyph(pred,gold) 或 token_equal(pred,gold)`**，
   在 `s2k_best` 的前 600 行上是 **0.7417**（`gly_raw` 只有 0.6550）。
   全集 `either` 待训练结束后重测。

5. **新增代码必须有测试**。本线程修掉的 12 个缺陷里有 6 个是「参数被静默忽略」类，
   行为正确但数值完全不动，只有测试或打印指纹才能发现。

6. **2026-10-27 新查实一个架构级缺陷：编码器完全没有绝对位置信息。**
   在 `--enc-pos` 之前，`s2k` 的 memory 是**一个 multiset**——反转或随机置换 1024 个
   token，logits 逐位不变；把同一个方块画在 patch (0,0) 和 (24,24)，memory 逐位相同、
   输出同一个 IDS。**两张只有墨迹位置不同的图，对这个模型是同一个输入**，
   而这恰好是 ⿰ 与 ⿱ 的差别。修复是一个 262k 参数的绝对 2D 位置向量
   （§4.6），默认关闭以兼容旧 checkpoint。这是目前优先级最高的一处改动。
   2026-10-29：修复已在真实权重上验证（§4.6 表），`pos1`（同 `s2k` 配置 + `--enc-pos`）
   epoch 3 就到 `EXT J raw 0.6100 / rt 0.7100 / beam-4 0.6950`，而 `s2k` 同 epoch 是 0.5800（rt）。

7. **误差的主体不是「摆错位置」，是「认错部件」**（§6.5，`s2k_best` 前 600 行）：
   `parts_substituted` 占全部错误的 **66%**，`operand_swap` 只有 **0.2%**。
   而且错的 207 张里只有 **24.6%** 在 beam 里有正确答案，所以**重排最多值 8.5 点**，
   比之前按 10.1 点估计的还要小。真正的大头是部件识别本身。

---

## 1. 任务与硬约束

| 项 | 定义 |
| -- | ---- |
| 输入 | 单字灰度图 |
| 输出 | **模型自己写出的 IDS 串**（例如 `⿰⿱⿱#(P)土厶⿱⿰丶⿰#(S)#(P)⿱一儿`） |
| 禁止 | 候选列表、检索、固定类别集、闭集分类头 |
| 原因 | 必须能描述**没有编码的字**和**新造的字**；闭集方案在 Ext J 上恒为 0 |
| 训练集 | CJK 基本区 .. Ext I |
| 测试集 | **Ext J**（U+323B0–U+3347F），训练中完全剔除 |
| 目标 | Ext J 上 100% |

「禁止候选列表」这一条直接决定了 loss 的形态：不能做 N 选 1 分类，只能做序列生成，
而序列生成又带来了等价类问题（同一个字有多种正确 IDS 写法），见 6.3。

---

## 2. 度量：口径与六个陷阱

### 2.1 三个口径

| 口径 | 定义 | 用途 |
| ---- | ---- | ---- |
| `glyph-equiv`（日志里的 `equiv`） | 预测串与金标串经过 `same_glyph()` 判定为同一字形 | **主指标**，这是任务的真正目标 |
| `token-exact` | 预测 token 序列与金标 token 序列完全一致（截到 EOS） | 衡量「拼写是否逐位正确」，无上限 |
| `strict` | 预测串与金标串字面完全相等 | 只用于诊断，**有硬上限，不要当主指标** |

### 2.2 三个已经踩过的坑

**坑一：字符串口径有 0.7675 的硬天花板。**
`IDSTokenizer.tokenize` 会把笔画链解析成基本笔画再展开，而 `decode` 只是拼接：

```
'#(-丿𠃌)'  ->  ['[', '-', '#(P)', '#(HSg)', ']']  ->  decode  ->  '[-#(P)#(HSg)]'
```

`decode(encode(gold)) == gold` 只在 **307/400 = 0.7675** 的金标上成立。
**一个完美的模型在 `strict` 口径上也不可能超过 0.7675。**
`night1` 训练 58 个 epoch 后 `fit` 恰好停在 0.7650，曾被误判为「分辨率不足」，
实际上那就是天花板。

**坑二：「误差累积 24 点」是跨口径相减的产物。**
曾经用 token 级 teacher-forced（0.9933）减去串级 free-running（0.7667）得到「差 24 点」。
两者根本不同尺度。同尺度下真实差距约 0.11。

**坑三：teacher-forced 可以低于 free-running。**
`s1` epoch 4 出现过 `teacher-forced whole-seq 0.7000` 而 `free-running 0.7850`，
差值为负。不是 bug：前者走原始 token 比较，后者走 `same_glyph` 等价比较。
**看到负的「累积误差」就说明又混口径了。**

### 2.3 防复发规则

- 任何新实验的报告必须成对出现 `glyph-equiv` 与 `token-exact`。
- 任何带留出集的评测脚本，第一行要打印 `train chars ∩ holdout chars = 0`。
- 跨模型比较必须在**同一评测循环、同一 n、同一 beam** 下做；n=200 时 1σ 约 3.5 个点。
- **跨模型比较必须在全集（4,405）上做，并且同时报 raw 与 rt 两种金标口径**（§2.4）。

### 2.4 另外两个度量陷阱（2026-10-27 查实，直接作废了旧结论）

**坑四：训练器的金标是「往返后」的字符串，`eval_gen` 用的是原始标签，两者差最多 15 点。**

`train_gen.eval_split` 在没传 `golds` 时用 `decode(encode(label))` 当金标；
`eval_gen` 用存盘的 label。往返在 23% 的标签上会改变字符串，而模型输出的正是
「往返空间」里的串，于是同一份权重、同一批图，两个口径差出一大截：

```
s2k_best, Ext J 前 200 张, 同一批评测 (temp/metric_gap.py)
  strict_raw 0.4150   equiv_raw 0.6600      <- eval_gen 口径
  strict_rt  0.4900   equiv_rt  0.7950      <- 训练器口径
  往返改变了字符串的样本：35/200
```

全集上同一现象更大：`s1_best` 4405 张 **raw 0.5557 / rt 0.7106（差 15.5 点）**，
`s2k_best` **raw 0.6518 / rt 0.8440（差 19.2 点）**。
**两个口径都不算错，但一个数字必须和它被测量时的口径绑定。**

**坑五：`labels_extj.jsonl` 未打乱，训练器只评前 200 行，而这个子集比全集难 6～10 点。**

`ho_ds = GlyphDS(hold_rows[:eval_samples], ...)`，`hold_rows` 直接按文件顺序取，没有 shuffle。

| 模型 | 前 200 行 | 全集 4,405 | 偏差 |
| ---- | --------- | ---------- | ---- |
| `s1_best` rt | 0.6050 | 0.7106 | **−10.6** |
| `s1_best` raw | 0.4950 | 0.5557 | −6.1 |
| `s2k_best` rt | 0.7950 | 0.8440 | −4.9 |
| `s2k_best` raw | 0.6600 | 0.6518 | **+0.8** |

偏差方向**不固定**，所以不能用「n=200 的 1σ≈3.5 点」来解释。
**结论：训练日志里的 `EXT J` 只能当趋势用，任何对外数字都要在全集上重测。**

### 2.5 坑六：`raw` 与 `rt` **都**不是准确率（2026-10-29 查实）

§2.4 只说「一个数字必须绑定口径」。但两个口径里**哪一个是对的**，之前没查。
答案是：都不是。把 `same_glyph` 与 `token_equal` 当成两个独立测试交叉列表，
`s2k_best` 在 Ext J **前 600 行**、beam 4 上是：

|                    | token 相同 | token 不同 |
| ------------------ | ---------- | ---------- |
| `same_glyph` 成立   | 197 | 196 |
| `same_glyph` 不成立 | **52** | 155 |

- **左下角 52 张（8.7%）是「不可达」样本**：模型输出的 **就是** 标签的 token 序列
  （`token_equal` 成立），但存盘标签含 `#(乛亅)` 这类参数化原始件，
  分词器会把它改写成 `[#(Hg)亅]`，所以 `decode(encode(gold)) != gold`。
  **对这批标签，任何模型都不可能让 `same_glyph(pred, gold)` 成立**，
  这 8.7 点是 `raw` 口径的硬上限缺口，不是模型的错。
- **右上角 196 张（32.7%）** 是 `same_glyph` 本来就该接受的重括号/重粒度写法
  （例：`⿰⿳八人口` 与 `⿰⿱⿱八人口` 是同一字，`⿱` 脊柱展开成 `⿳`）。

所以：

| 口径 | 600 行上 |
| ---- | -------- |
| 字面相等 | 0.3283 |
| `same_glyph(pred, gold)`（= `gly_raw`） | 0.6550 |
| `token_equal` | 0.4150 |
| **`either` = 两者取并** | **0.7417** |

**`either` 才是准确率**，理由不是「取松的那个」，而是左边那格：
接受的是一条**逐位等于标签 token 序列**的输出。可以安全并上它，因为标签在
token 空间是**单射**的——4,405 个留出标签给出 4,298 个不同 token 序列，
**没有一个序列被两个不同的标签共享**（107 个重复是同一个字的两张图，
`tools/metric_audit.py --injective`）。所以「token 相同」不可能蒙对别的字。

`rt` 口径（`same_glyph(pred, rt(gold))`）比 `either` **还高**（全集 0.8440 vs 600 行 0.7417），
因为它拿被改写的 `rt` 串去做字形等价判定，属于**过度接受**，不能用。

工具：`tools/metric_audit.py`（2×2 表 + `--injective`）；
`tools/eval_all.py` 已新增 `tok_raw` 与 `either` 两列，之后对外只用 `either`。


---

## 3. 数据

| 文件 | 行数 | 说明 |
| ---- | ---- | ---- |
| `data_codecharts/labels_c150.jsonl` | 267,571 | 主标签集，**内含全部 4,405 条 Ext J** |
| `data_codecharts/labels_extj.jsonl` | 4,405 | 留出测试集 |
| `data_hi/images/` | 269,219 张 | 384×384 灰度 PNG，1.64 GB，**高分辨率渲染已存在，换分辨率无需重渲染** |
| `data_codecharts/images/` | 267,571 张 | 64px 渲染 |

训练时按 `composed` 字段过滤 Ext J（`is_extj` = `0x323B0 <= ord(ch) <= 0x3347F`）：

```
train 255271  val 7895  extj 4405
```

> ⚠️ **`labels_c150.jsonl` 本身就包含 Ext J。** 任何脚本只要用它当训练集而不做 `is_extj` 过滤，
> 得到的就是训练集泄漏。`tools/retrieval_ids.py` 曾经因此报出 0.9975 的假成绩（见 `HISTORY.md` 5.12）。
> 生成式训练器 `tools/train_gen.py` 是过滤过的，所以它的数字有效。

标签规范化：`--canon-labels` 会把等价字形归一到左结合二元范式，
实测重写 **120,190 / 255,271** 条。它让同一个字的多种写法收敛到一种，降低学习难度。

---

## 4. 模型结构

### 4.1 总览

```
image (1×H×W)
  └─ SwinEncoder ──► memory  (B, N, 256)     N = memory token 数
        │
        └─► TransformerDecoder (causal) ──► token 序列 ──► IDS 串
```

### 4.2 编码器 `model/encoder.py`

- patch embedding：`Conv2d(1, enc_width, patch_size, patch_size)`
- `stages` 个 Swin stage，每 stage `depths[i]` 个 block，窗口 `ws=8`，奇偶 block 交替 shift
- 非末 stage 后接 `PatchMerge`（宽 ×2，空间 ÷2）
- 末尾 `LayerNorm + Linear(dim, embed_dim)` 投影到解码器宽度
- **可选** 绝对 2D 位置向量 `--enc-pos`（见 4.6）

**关键参数 `stages`**：决定输出网格大小 = memory token 数。

| 配置（64px，patch 4） | 输出网格 | memory token |
| --------------------- | -------- | ------------ |
| `stages=4`（历史默认，金字塔 `(2,2,6,2)`） | 2×2 | **4** |
| `stages=3` | 4×4 | 16 |
| `stages=2` | 8×8 | 64 |
| `stages=1` | 16×16 | **256** |

stage 越少，**token 越多而且越快**（少一整个 stage 和 merge）。
代价是宽度不再倍增，所以要显式给 `enc_width`（见 5.4）。

**窗口大小 `ws` 现在可配（`--enc-window`，默认 8），因为它决定感受野相对于字形的比例**
`ws * patch_size / image_size`：64px 时 8 个 patch = 半个字，128px 时只有四分之一个字。
同一个 `s1` 权重载入 128px / 1024 token 后 Ext J **top-1 与 beam-4 都是 0.0000**，
把 memory 平均池化回 16×16 仍然是 0.0000（`temp/grid_diagnosis.py`，n=96），
说明不是「token 数变了」，而是**编码器特征的感受野变了**。
所以换分辨率必须同时考虑 `--enc-window`（窗口 ×2 ≈ 算力 ×4），不能只改图像尺寸。

> 顺带查实一个静默失效：`encoder._attn_mask(8)` 返回值**全为 0**（实测 nonzero = 0），
> 即 shift 窗口那半个 block 实际是**无掩码**的局部注意力，而不是 Swin 语义。
> 这是本项目的第六个「参数被静默忽略」类缺陷。**本次不动它**：
> 修正它会改变所有既有 checkpoint 的行为，而现状（更多跨窗口混合）对「整字需要全局整合」
> 反而有利。要改就单独做对照实验。

### 4.3 解码器 `model/decoder.py`

- `token_embed` + 可学习 `pos_embed`，`dec_depth` 层，每层 self-attn(mask) + cross-attn(memory) + FFN
- `lm_head` 输出词表分布
- `forward(..., causal=True)`；`causal=False` 只用于实验（实测无效，见 6.4）

### 4.4 词表（`temp/gen/s1_vocab.txt`，235 个 token）

| 类别 | 数量 | 例子 |
| ---- | ---- | ---- |
| 特殊 | 4 | `<BOS> <EOS> <PAD> <UNK>` |
| IDC 结构算符 | 16 | `⿰ ⿱ ⿲ ⿳ ⿴…⿿`（含一元 `⿾ ⿿`） |
| 括号遍历参数 | 53 | `[1:]` `[.,]` `[l,b]` `[:-1]` |
| 笔画 primitive | 40 | `#(H)` `#(S)` `#(P)` `#(HSg)` |
| 单字部件/笔画 | 119 | `口 木 亠 辶 丶 一 𠃊 …` |
| 其它 | 3 | `[` `]` `-`、`z` |

注意：**这是一个混合词表**——既有笔画 primitive 也有基础部件。用户最初反馈的
「加了基础部件反而更差」不是词表本身的问题，而是当时编码器只给了解码器 4 个空间位置，
连 7 个部件都摆不下（见第 6 节）。

### 4.5 文法约束解码 `tools/grammar_decode.py`

IDS 是前缀记法的树：

```
node := IDC node node | IDC node node node | leaf
```

`IdsGrammar` 是一个下推自动机，按当前栈决定「下一个 token 允许集合」，
`<EOS>` 只在树完整时可达。它以三种状态缓存成 `(3, vocab)` 掩码，每步只做一次索引。

效果（`s3_best.pt`，400 张 Ext J）：**有文法 0.5675，无文法 0.1425**。
无约束时模型会输出 `⿱一⿱二⿱二…` 这种无法解析的串，所以文法必须开。

两个已修的正确性缺陷：

- **笔画链括号组必须占一个父槽位。** `#(丨b一-丨)` 被切成
  `['[', '#(S)', '#(H)', '-', '#(S)', ']']`，它是一个叶子；旧代码在 `]` 时不动栈，
  导致所有以笔画链结尾的字永远无法 `EOS`。
  单 token 的修饰符（`[1:]` `[.,]` `[l,b]`）仍然不占槽位。
- **`⿾`/`⿿` 是一元算符**，旧的手抄 arity 表写成 2。现在直接
  `from idsparser.parser import IDC_ARITY`，不再手抄。

修复后可达性：`labels_c150` 剩 **1/267,571** 被拒（那是词表缺 token，不是文法），
`labels_extj` **0/4,405**。

### 4.6 位置信息：一个被漏掉的架构部件（2026-10-27 查实）

**结论先说：在 `--enc-pos` 之前，编码器输出对「墨迹在哪」是完全不敏感的。**

推理链只有三步，每一步都能单独验证：

1. patch embedding 是 `Conv2d(1, W, patch_size, patch_size)`，**非重叠**，不含位置信息；
2. 编码器里唯一的另一个位置信号是窗口内的**相对**位置偏置 `rp`，
   它只区分「同窗口内谁在谁的左边」，不区分「窗口在哪」；
3. 解码器的交叉注意是 `cross_attn(norm2(x), memory, memory)`，
   对 memory 的**顺序是一个集合函数**，没有任何位置项。

三步合起来的可检验预测是「memory 是一个 multiset」。实测（`temp/position_probe.py`、
`temp/position_blind.py`，权重 `s2k_best.pt`，128px / patch 4 / ws 8 / 1024 token）：

| 操作 | 结果 |
| ---- | ---- |
| 反转 1024 个 memory token 的顺序 | 最后一步 logits **完全相同**，max\|diff\| 3.8e-06 |
| 随机置换 1024 个 memory token | **完全相同**，max\|diff\| 4.3e-06 |
| 同一方块画在 patch (2,2) vs (10,10) | memory **multiset 逐位相同**，gap **0.0** |
| 同一方块画在 patch (0,0) vs (24,24) | 同上，且**输出同一个 IDS** |

也就是说：**两张只有墨迹位置不同的图，对这个模型是同一个输入。**
对一个汉字来说，这恰好是 ⿰ 与 ⿱ 要区分的东西。
模型仍然能拿到「每个 32×32 px 窗口内部」的相对排布（128px 字的四分之一），
这才是它能做到 0.65 而不是 0 的原因。

**修复**：`--enc-pos`，在编码器输出上加一个可学习的绝对 2D 位置向量。

```python
out = self.proj(x.view(B, H * W, D))
if self.pos is not None:            # (1, 32*32, 256)，std 0.02
    out = out + self.pos[:, : out.shape[1]]
```

- 位置必须加在**编码器内部**，因为所有调用方（`eval_split`、`eval_gen`、
  `eval_all`、各探针）都是直接调 `model.encoder(...)`。
- 因为解码器是集合函数，**给每个 token 打上「它在哪」的标签就等于修好了**；
  token 顺序仍然不影响输出，这是正确的，不是缺陷。
- 新增 262,144 个参数（1024 × 256），8.13M → 8.39M。单 token 加法，实测无速度影响。
- 默认**关闭**，`model_kwargs_from_checkpoint` 缺省 `enc_pos=False`，
  所以 `--enc-pos` 之前写下的所有 checkpoint 仍然能原样重建。
- 契约测试四条：`test_encoder_without_pos_is_blind_to_absolute_position`（锁住缺陷）、
  `test_encoder_with_pos_can_tell_where_the_ink_is`（锁住修复）、
  `test_enc_pos_round_trips_through_a_checkpoint`（新旧 checkpoint 都能重建）。

> 顺带修掉一个由此暴露的 off-by-one：`SwinEncoder` 循环里的 `H //= 2`
> 在**最后一个 stage 之后也会执行**，所以用它算输出网格会少一半
> （64px/1 stage 得 8×8，实际是 16×16）。新增 `out_grid` 时改为独立计算，未被其它代码使用。

**2026-10-29 在真实权重上复测（同一探针，同一张图上把墨迹挪位置）：**

| 权重 | `--enc-pos` | 墨迹 (2,2) vs (10,10) 的 memory multiset 差 | 输出 IDS 是否相同 |
| ---- | ----------- | ----------------------------------------- | ----------------- |
| `s2k_best`（epoch 26） | 无 | **0.00e+00** | 相同 |
| `pos1_best`（epoch 2） | 有 | **3.09e-01** | 不同 |

所以缺陷和修复都在真实权重上成立，不是只在单元测试里成立。
注意：缺陷**没有**表现为 ⿰/⿱ 互换——`s2k` 的错误里 `operand_swap` 只占 0.2%
（§6.5）。窗口内的相对位置足以分开左右上下；丢的是「部件在字的哪一块」，
所以 `--enc-pos` 的收益要靠整体准确率来判断，不能靠这个错误类来数。

> 诚实说明：这两个修复**没有涨点**（同 checkpoint 同图：旧规则 0.5550 / 新规则 0.5375，
> 在 n=400 的噪声内），因为只有 0.036% 的标签用到这些结构。它是正确性修复，不是优化。

---

## 5. 怎么训练

### 5.1 最小可跑命令

```bash
python -m tools.train_gen \
  --image-size 64 --enc-stages 1 --enc-depths 6 --enc-width 256 \
  --embed-dim 256 --dec-depth 3 --num-heads 8 \
  --batch-size 96 --lr 4e-4 --epochs 70 --workers 6 \
  --eval-every 2 --eval-samples 200 --beam 4 \
  --loss ce --canon-labels --seed 11 \
  --run-name s1 --save-dir temp/gen
```

产物：`temp/gen/s1_last.pt`（每次评测都写）、`temp/gen/s1_best.pt`（Ext J 提升时写）、
`temp/gen/s1_vocab.txt`（词表，续训/评测要用）。

### 5.2 本机（RTX 4060 Ti 8 GB）推荐配置

```powershell
# 256 token，~11 min/epoch（含每 2 epoch 一次评测），8.1M 参数
.venv\Scripts\python.exe -m tools.train_gen `
  --image-size 64 --enc-stages 1 --enc-depths 6 --enc-width 256 `
  --embed-dim 256 --dec-depth 3 --num-heads 8 `
  --batch-size 96 --lr 4e-4 --epochs 70 --workers 6 `
  --eval-every 2 --eval-samples 200 --beam 4 --loss ce --canon-labels `
  --seed 11 --run-name s1 --save-dir temp/gen
```

现成脚本：[`../tools/run_s1.ps1`](../tools/run_s1.ps1)（含当时的选择理由）、
[`../tools/run_night2.ps1`](../tools/run_night2.ps1)（两阶段串行过夜）、
[`../tools/run_night.ps1`](../tools/run_night.ps1)（历史配置）。

### 5.3 数据与训练参数

| 参数 | 默认 | 说明 |
| ---- | ---- | ---- |
| `--data-root` | `data_codecharts` | 换 `data_hi` 用 384px 渲染 |
| `--labels` / `--holdout-labels` | `labels_c150.jsonl` / `labels_extj.jsonl` | |
| `--image-size` | 128 | 64 就够；见 5.6 |
| `--max-seq-len` | 96 | IDS 串上限 |
| `--batch-size` / `--accum` | 64 / 1 | 有效 batch = 两者相乘 |
| `--lr` | 3e-4 | 实测 4e-4 更稳 |
| `--epochs` / `--deadline` | 8 / 空 | deadline 在 epoch 边界检查，保护过夜任务 |
| `--eval-every` / `--eval-samples` / `--beam` | 1 / 400 / 5 | 评测开销随 `eval-samples × beam` 增长 |
| `--loss` | `ce` | `ce` 是本项目唯一验证有效的；`margin`/`marginal` 见 6.4 |
| `--canon-labels` | 关 | **建议开** |
| `--multi-ref` | 1 | 一个图对应多个正确 IDS 的样本数 |
| `--seed` | 0 | 11 是历史基线 |
| `--max-train` | 0（全量） | 冒烟测试用 |

### 5.4 架构参数——注意这里曾经有三个「假参数」

| 参数 | 含义 | 坑 |
| ---- | ---- | -- |
| `--enc-stages` | Swin stage 数。**直接决定 memory token 数** | 最重要的一个 |
| `--enc-depths` | 逐 stage 的 block 数，如 `6` 或 `2,2,2` | 不给则用历史金字塔 `(2,2,6,2)` |
| `--enc-depth` | 每个 stage 的 block 数（单值） | 曾经**收下但从不往下传** |
| `--enc-width` | Swin 基础宽度 | 曾经**不存在**，写死 128 |
| `--patch-size` | patch 大小 | 曾经声明默认 8 却按 4 跑 |
| `--embed-dim` | 解码器宽度、memory 投影宽度 | |
| `--dec-depth` / `--num-heads` | 解码器层数 / 头数 | 3 层已够；加深收益小 |

**为什么这几个坑致命**：`--enc-depth` 被静默忽略时，所有「`--enc-depth 2` vs `6`」的对照实验
都是同一个模型在跟自己比；`--enc-width` 不存在时，去掉金字塔会顺手砍掉 80% 参数，
「空间分辨率」和「容量」被绑死，实验结论就说不清了。
现在 `--enc-depth` 表示每 stage block 数，`--enc-depths` 逐 stage 指定，两者都不给才回到历史金字塔（旧 checkpoint 仍能原样重建）。

### 5.5 续训 / 过夜 / 梯度累积

```bash
# 续训：架构参数必须重新给一遍，模型是从 state_dict 恢复的
... --resume temp/gen/s1_last.pt --deadline 2026-10-27T09:00:00

# 显存不够时用累积：有效 batch = 40 × 2 = 80
... --batch-size 40 --accum 2
```

- `--resume` 恢复 model / optimizer / scheduler / step / epoch / best，并自动读回 `*_vocab.txt`。
- `--deadline` 是 ISO 时间戳，**在 epoch 开始时检查**，不会打断 epoch。
- `--accum` 按 `1/accum` 缩放 loss，每 `accum` 个 micro-batch 才 `step()`。

### 5.6 实测开销（RTX 4060 Ti 8 GB，batch 96，每样本毫秒）

| 配置 | memory token | 参数 | ms/样本 | 显存峰值 | epoch |
| ---- | ------------ | ---- | ------- | -------- | ----- |
| night1 4 stage 金字塔 | 4 | 52.5M | ~3.5 | — | ~10 min |
| s3 3 stage | 16 | 25.0M | 3.48 | — | ~7.3 min |
| **s1 64px p4 (6,) w256** | **256** | **8.1M** | **2.19** | 3744 MiB | **~10.6 min** |
| 1024 tok 128px p4 (6,) w256, B=40 | 1024 | 8.1M | 8.26 | 5719 MiB | ~35 min |
| 1024 tok 128px p4 (4,) w256, B=48 | 1024 | — | 6.00 | 5045 MiB | ~25.5 min |
| 1024 tok 128px p4 (4,) w192, B=48 | 1024 | — | 4.72 | 4159 MiB | ~20 min |

> **显存陷阱**：1024 token 在 batch 64 时峰值 **9088 MiB**，超过物理 8188 MiB，
> 于是走 Windows 共享显存，每样本从 8.26 ms 劣化到 **43.56 ms（5.3×）**。
> 8 GB 卡上跑大图必须靠 `--accum` 而不是加大 batch。
> 另外 beam 搜索评测本身要额外显存，`--batch-size` 要给评测留出 2 GB 以上余量。

> **上表的 ms/样本是在 target 长度 48 下测的，而训练器把每条标签 padding 到
> `--max-seq-len = 96`，平均 IDS 只有 ~14 个 token。**
> 解码器在每个位置都要对整段 memory 做交叉注意，所以 1024 token 时
> **约四分之三的 step 时间花在 pad 上**：实测 0.60 s/step。
> `TrimCollate`（`tools/train_gen.py`）改成**只 padding 到本 batch 内最长的那条**，
> 实测 **0.34 s/step（1.7×）**，epoch 从 ~59 min 降到 ~36 min。
> 它不是近似：pad 永远在 `<EOS>` 之后、解码器是因果的、`pad_id` 又在 loss 里被忽略，
> 所以每个真实位置的 logit 逐位不变（
> `tests/test_gen_contract.py::test_trimmed_batch_leaves_real_logits_alone`）。
> 结论：**本表数字偏乐观约 2×，报告 epoch 时间时应以 s2k 的实测为准。**

---

## 6. 效果

### 6.1 全集同口径对照（4,405 张 Ext J、beam 4、两种金标口径）

**这是本文唯一可用于对外引用的表。** 全部由同一个脚本
`tools/eval_all.py` 在一次运行里算出：同一评测循环、同一 4,405 张图、同一 beam、
同一 `same_glyph`；`raw` 与 `rt` 是同一批预测对两种金标串的判定（§2.4）。
分辨率按各模型训练时的来：≤64px 的模型读 `data_codecharts`，128px 的读 `data_hi`。

| 模型 | token | 参数 | epoch | gly_raw | gly_rt | beam4_raw | beam4_rt | strict_raw |
| ---- | ----- | ---- | ----- | ------- | ------ | --------- | -------- | ---------- |
| `night1` | 4 | 52.5M | 58 | 0.6068 | 0.7743 | 0.6928 | 0.8908 | 0.3019 |
| `s3` | 16 | 25.0M | 12 | 0.6041 | 0.7757 | 0.6981 | 0.8988 | 0.2999 |
| `s1` | 256 | 8.1M | 4 | 0.5557 | 0.7106 | 0.6624 | 0.8490 | 0.2883 |
| **`s2k`** | **1024** | **8.1M** | **26** | **0.6518** | **0.8440** | **0.7276** | **0.9446** | 0.3185 |

读法：

- **`s2k` 是唯一全面领先的模型**，比次优高 **+4.5（raw）/ +7.0（rt）** 个点，参数只有 `night1` 的 15%。
- **`s1`（256 token，4 epoch）在全集上是最差的**，比 `night1`（58 epoch）低 **5.1（raw）/ 6.4（rt）** 点。
  旧版本文第 1 条结论把它写成「4 个 epoch 超过 58 个 epoch」，
  那是 `s1` 的 rt 口径 0.6050 去比 `night1` 的 raw 口径 0.5800，再叠加子集偏差，**已作废**（§2.4）。
- token 4 → 16 几乎没有变化（0.6068 → 0.6041），**16 token 时代所谓的收益同样是度量假象**。
- `beam4_rt 0.9446` 说明「正确答案已在候选里」的空间只剩 **10.1 点**（旧版本文引用的 18.5 点是混口径算出来的）。
- 本表**没有 `either` 列**：`either` 是 §2.5 之后才定义的对外口径，
  `s2k_best` 的 600 行上它是 0.7417（`gly_raw` 0.6550）。全集 `either` 要重跑 `tools/eval_all.py`。

`s2k` epoch 26（best）的训练器指纹（n=200，训练器口径 = rt）：

```
fit(train imgs) 0.9850 [strict 0.9700] n=200
in-domain      0.9150 [strict 0.9000] n=200
EXT J          0.7950 [strict 0.4900] n=200
token-exact    fit 0.9700 | in-domain 0.9000 | EXT J 0.4900
beam-4 命中     fit 1.0000 | in-domain 0.9850 | EXT J 0.8800
teacher-forced whole-seq 0.9350, token 0.9942 | free-running 0.9450
encoder spread 0.0485
```

### 6.2 学习曲线

训练器口径（= `gly_rt`，n=200，未打乱 head 子集，**只用于看趋势**）：

| epoch | `s1`（256 tok，64px） | `s2k`（1024 tok，128px） |
| ----- | --------------------- | ------------------------ |
| 2 | 0.4500 | 0.4500 |
| 3 | — | 0.5800 |
| 4 | **0.6050**（该 run 的终点） | 0.5750 |
| 5 | — | 0.6350 |
| 6 | — | 0.6750 |
| 9 | — | 0.7100 |
| 12 | — | 0.7800 |
| 19 | — | 0.7900 |
| 26 | — | **0.7950** |
| 28 | — | 0.7750 |

两个 run 在 epoch 2 **完全同分（0.4500）**，之后 `s2k` 缓慢拉开。
所以把 token 从 256 加到 1024 **没有换来更快的收敛**（到 0.6050 用了 5 个 epoch，`s1` 用 4 个），
换来的是**高 19 点的上限**。这与旧版本文「token 数每翻 4 倍就把 epoch 砍一个数量级」的读法相反，
后面那句「58 个 epoch 的 4-token 模型不如 4 个 epoch 的 256-token 模型」也因此作废。

epoch 26 之后开始回落（0.7950 → 0.7800 → 0.7750），而 `fit` 仍在上升（0.9750 → 0.9850），
是**过拟合 Ext J 的迹象**：`in-domain` 同期从 0.9150 升到 0.9450。
`--epochs 28` 恰好停在拐点之后，若继续跑应加早停或 dropout。


### 6.3 等价类与 loss 设计

一个字形对应多种正确 IDS 写法，所以目标是**集合**而不是单串：

- `target_set(gold)`：同一字形的所有可接受写法
- `canonical_form()`：左结合二元范式，把等价写法归一到一种
- `same_glyph(pred, gold, cap=256)`：对称的字形等价判定，**主指标的实现**
- `token_equal()` / `token_roundtrip()`：token 级度量与往返可行性

`--loss` 三种取值：`ce`（逐 token 交叉熵，对等价类用 `--multi-ref` 多参考答案展开）、
`marginal`（对目标集合做边缘似然）、`margin`（结构化 margin，需候选缓存 `--cand-k/--cand-cache`）。
**实测只有 `ce` 稳定**，另两种在当前规模下没有超过它。

### 6.4 已证伪——不要再做

每一条都是拿基线做过对照、并且输了的，**在 4-token 编码器上**测得：

| 方向 | Ext J | 基线 |
| ---- | ----- | ---- |
| CE 微调 40k 子集 | 0.5733 | 0.5883（灾难性遗忘） |
| 随机前缀 token 噪声 p=0.25 | 0.5833 | 造出推理时不存在的状态 |
| scheduled sampling p=0.5 | 0.2833 | 直接崩 |
| 非因果改写 | 0.4150 | 破坏已经正确的 token |
| 非因果重排序 | 0.4250 | 双向模型缺判别力 |
| beam 长度归一化 alpha 0/0.3/0.6/1.0 | 0.5667/0.5633/0.5633/0.5600 | 单调变差 |
| 收敛后低 LR 续训 | 0.5700 | 已到最优点 |
| beam 1→16 | top-1 仅 +1.5 | — |
| 无文法约束解码 | 0.1425 | 文法约束 0.5675 |

> 注意：这些结论是在「4 个 memory token」的模型上得到的。换编码器后
> 其中一部分（尤其是 beam 重排类）值得在 1024-token 模型上重新测一次，
> 但期望值要按**修正后**的空档算：`beam4_rt 0.9446` 与 `gly_rt 0.8440` 之间只有
> **+10.1 点**（全集口径），不是旧版本文写的 18.5 点（那是混口径的产物，见 §2.4）。
> 所以重排实验的优先级低于 §9.3 的第 2、3 条。

---

### 6.5 错误分类：错在哪一类（2026-10-29，`s2k_best`，Ext J 前 600 行）

一个准确率数字不能告诉你下一步该改什么，所以把每个错误塞进唯一一类
（`tools/error_taxonomy.py`），并标出「beam 里是否已经有正确答案」：

| 类 | 数量 | 占比 | beam 里有正确答案 | 占该类 |
| -- | ---- | ---- | ----------------- | ------ |
| `correct` | 393 | 0.655 | — | — |
| `operand_swap`（同一组部件，某节点左右/上下颠倒） | 1 | 0.002 | 1 | 1.000 |
| `same_parts`（同一组部件，别的排布） | 14 | 0.023 | 10 | 0.714 |
| `parts_missing` | 9 | 0.015 | 4 | 0.444 |
| `parts_extra` | 3 | 0.005 | 2 | 0.667 |
| **`parts_substituted`（部件数相同，换掉了某些部件）** | **136** | **0.227** | 18 | 0.132 |
| `parts_mixed` | 44 | 0.073 | 16 | 0.364 |
| `unparsable` | 0 | 0.000 | — | — |

三个结论：

1. **误差的主体是「认错部件」，不是「摆错位置」。** `parts_substituted` 一项占
   全部错误的 **66%**（136/207），`same_parts` + `operand_swap` 合起来只有 **7%**。
   `operand_swap` 只有 0.2%，说明**位置盲区并没有表现为 ⿰/⿱ 互换**——
   窗口内的相对位置（每个 32×32 px 窗口）已经足够让模型把左右上下分开，
   它丢的是「这个部件在字的哪一块」，而那个信息不是用来区分 ⿰/⿱ 的。
2. **可排序空间很小**：错了的 207 张里只有 51 张（24.6%）beam 里有正确答案，
   对应 top-1 0.655 → beam-4 0.740 的 **8.5 点**。**排序/重排最多值 8.5 点**，
   而且这一条还要打折：见 §6.4 的最后一段（图库重组验证的自相似度只有 0.03–0.13，
   渲染重排在布局精度提上来之前不可用）。
3. **罕见结构明显更差**：按金标根算子分，⿰ 0.683（n=378）、⿱ 0.685（n=168）都正常，
   而 ⿳ **0/5**、⿺ 0.278（n=18）、⿸ 0.444（n=9）。⿳ 的 5 张全部被写成 ⿱，
   这是**能力问题**，不是噪声——训练集里 ⿳ 的占比太低。


## 7. 已修复的缺陷清单

| # | 缺陷 | 影响 | 判据 |
| - | ---- | ---- | ---- |
| 1 | `decode(encode(gold)) != gold`，往返率仅 0.7675 | 字符串指标有硬上限，`fit` 饱和被误判为分辨率不足 | 逐条统计往返 |
| 2 | token 级与串级指标跨口径相减 | 虚报「误差累积 24 点」 | 同尺度重算 |
| 3 | 文法括号内只允许完整参数 | 拒绝合法笔画链 | 可达性统计 |
| 4 | 笔画链括号组关闭时不占父槽位 | 以笔画链结尾的字永远无法 EOS | 可达性 95→1 |
| 5 | `⿾`/`⿿` arity 手抄成 2（实为一元） | 一元结构全部被拒 | 改为从 parser 导入 |
| 6 | `--enc-depth` 被静默忽略 | 所有深度对照实验是同模型自比 | 打印 `enc_depths` |
| 7 | `--patch-size` 声明默认 8、实际按 4 跑 | 参数一旦真传下去会静默改架构 | 改为 4 并真正传递 |
| 8 | `--enc-stages` 无对应 `enc_width`，去金字塔即砍 80% 参数 | 分辨率与容量混淆 | 新增 `--enc-width` |
| 9 | `_attn_mask(ws)` 返回全零（shift 窗口那半个 block 实际无掩码） | 与 Swin 语义不符；**本次不改**，改会动所有既有 checkpoint，且现状对整字全局整合有利 | `torch.unique(_attn_mask(8))` = `[0.]` |
| 10 | 训练器评 Ext J 用 `hold_rows[:200]`（未 shuffle） | 子集比全集难 6～10 点，方向不定 | §2.4 表 |
| 11 | 训练器金标是 `decode(encode(label))`，`eval_gen` 用原始 label | 同权重同图差最多 19 点 | `temp/metric_gap.py` |
| 12 | 标签统一 padding 到 96，平均 IDS 仅 ~14 token | 1024 token 时 ~75% 的 step 花在 pad 上 | `TrimCollate`，0.60 → 0.34 s/step |
| 13 | **编码器没有任何绝对位置信息**：patch 投影是非重叠卷积，唯一位置信号是窗口内相对偏置，解码器交叉注意又是集合函数 | **memory 成为 multiset：墨迹换位置，模型输出不变**（实测 gap 0.0） | `--enc-pos`，`test_encoder_without_pos_is_blind_to_absolute_position` |
| 14 | `SwinEncoder` 里 `H //= 2` 在最后一个 stage 后也执行 | 用它算输出网格会少一半（64px/1 stage 得 8×8，实际 16×16） | 独立计算 `out_grid` |
| 15 | 主指标口径只有一个方向是错的：`gly_raw` 有 8.7% 的标签**不可达**，`gly_rt` 又过度接受 | 报出的数字要么低 8.7 点、要么高 ~10 点 | §2.5 的 2×2 表；`tools/metric_audit.py --injective` |

另外两个工具级问题：`tools/eval_gen.py` 不读 checkpoint 的 `enc_stages`（导致 `s3_best.pt` 根本加载不了），
`tools/check_grammar_reach.py` 的 `reachable()` 把 `<EOS>` 喂给 `advance()`（导致报告「全部标签不可达」）。
两者都已修。

第 10、11 条**尚未修**，只在文档里记录了口径；修它们会改变所有历史数字的读法，
应与 §9.3 第 1 条（把 `tools/eval_all.py` 定为准评测）一起做。
第 15 条已经修了：`tools/eval_all.py` 现在同时出 `gly_raw`、`gly_rt`、`tok_raw`、`either`，
对外只用 `either`。

---

## 8. 复现与验证

```powershell
# 全部测试（179 passed, 11 skipped）
.venv\Scripts\python.exe -m pytest tests -q

# 只用项目虚拟环境，系统 python 没有 torchvision
.venv\Scripts\python.exe -m ruff check model\ tools\

# 【推荐】全集同口径评测：一次算出 raw 与 rt、top-1 与 beam-4
$env:PYTHONPATH = "D:\Github\ocr"
.venv\Scripts\python.exe -m tools.eval_all --models s2k_best

# 单独评测一个 checkpoint（必须给 --vocab；注意它报的是 raw 口径、且默认只取前 N 张）
.venv\Scripts\python.exe -m tools.eval_gen `
  --checkpoint temp/gen/s2k_best.pt --vocab temp/gen/s1_vocab.txt `
  --data-root data_hi --splits extj --max-samples 4405 --beam 4 --batch-size 32

# 检查文法可达性（任何金标都必须被接受）
.venv\Scripts\python.exe -m tools.check_grammar_reach
```

训练前自检三件事：

1. `train chars ∩ holdout chars = 0`（训练器会打印 `train / val / extj` 行数）。
2. 打印出的 `enc_depths` 与 `params` 是否符合预期（防止架构参数被静默忽略）。
3. `encoder spread` 是否远大于 0；接近 0 说明编码器对图像不敏感，
   训练器会直接打 WARNING——这时 loss 会继续下降而准确率恒为 0。

相关测试：`tests/test_gen_contract.py`（25 个，含估计器精确性、因果性、图像依赖性、
UNK 不可能性、缓存部分批次拒绝、编码器塌缩检测）、
`tests/test_grammar_decode.py`（19 个，含括号规则与一元算符）。

---

## 9. 当前状态与下一步

### 9.1 已完成：`s2k`，1024 token（2026-10-27 09:05 结束）

```
data_hi / 128px / patch 4 / 1 stage / depths (6,) / width 256 / enc-window 8
decoder 3 × 256, 8 heads / ce / canon-labels / seed 11
batch 40 × accum 2 (有效 80) / lr 4e-4 / eval 每 epoch, n=200, beam 4
--epochs 28 --deadline 2026-10-27T09:00:00
```

**结果：epoch 26 最优，全集 Ext J `gly_raw 0.6518` / `gly_rt 0.8440`，beam-4 `0.7276` / `0.9446`
（§6.1），是目前最好的模型。** 跑到 `--epochs 28` 自然结束（不是 deadline 截断），
epoch 26 之后已见过拟合迹象（§6.2）。

两段脚本，第二段在 epoch 2 之后加了 `TrimCollate` 提速（见 5.6）：

| 阶段 | 脚本 | 日志 | 结果 |
| ---- | ---- | ---- | ---- |
| 1（epoch 1-2） | [`../tools/run_s2k.ps1`](../tools/run_s2k.ps1) | `temp/gen/s2k.log` | e1 Ext J 0.1750 / beam 0.2500；e2 **0.4500 / 0.6050** |
| 2（epoch 3-28） | [`../tools/run_s2k2.ps1`](../tools/run_s2k2.ps1) | `temp/gen/s2k2.log` | 从 `s2k_last.pt` 续训，36 min/epoch |
| 复核 | `tools/eval_all.py` | `temp/gen/full_eval_refs.log`、`full_eval_base.log` | 全集四模型同口径，§6.1 |

**token 翻 4 倍换来的是上限，不是速度。** `s2k` 与 `s1` 在 epoch 2 完全同分（0.4500），
`0.6050` 这个点 `s1` 用 4 个 epoch、`s2k` 用 5 个；但上限从 0.6050 抬到 0.7950（训练器口径）。
每个 epoch 还贵 5 倍（36 min vs 10.6 min）。

选 128px 而不是 64px+patch2：同样 1024 个 token、同样的模型算力，
但每个 patch 内有 4 倍像素，信息严格更多；`data_hi` 已有 384px 渲染，无需重做数据。
**代价是这个改动同时换了两个变量**（token 数与每 patch 像素数），本次无法分离（§9.4）。

**token 数的上限是被显存卡住的，不是被想法卡住的**（本机实测，`8.63 ms/样本` 起）：

| 配置 | token | ms/样本 | 显存峰值 | epoch |
| ---- | ----- | ------- | -------- | ----- |
| 128px p4 B=40 | 1024 | 8.63 | 5710 MiB | ~37 min |
| 128px p4 B=48 | 1024 | 10.06 | 6828 MiB | 给 beam 评测留不下余量 |
| 160px p4 B=32 | 1600 | 20.47 | 7051 MiB | 已开始吃余量 |
| 192px p4 B=24 | 2304 | 72.92 | 7571 MiB | 掉进共享显存（5.4×） |
| 192px p4 B=32 | 2304 | 157.78 | 10056 MiB | 超过物理显存 |

所以「继续每步翻 4 倍」在本机到 1024 就停了；再往上要么换卡，要么把 `--accum` 用到极端。

### 9.2 本次两次前置核查（新增）

**(a) 划分无泄漏（2026-10-26 复核，`train_gen.py:836` 的过滤 + seed 11 的 shuffle）。**

| 量 | 值 |
| -- | -- |
| rows | train 255,271 / val 7,895 / extj 4,405 |
| 不同字 | train 96,477 / val 7,555 / extj 4,298 |
| train∩extj 字 | **0** |
| val∩extj 字 | **0** |
| train∩extj 图片文件 | **0** |
| 出现在任何训练标签串里的 Ext J 码位 | **0** |
| 训练集覆盖的 Unicode 区块 | 基本区 + Ext A/B/C/D/E/F/G/H/I |
| 词表来源 | 仅 `train_rows`（`train_gen.py:865`），235 token |

注意 `train∩val 字 = 6311`：`in-domain` 衡量的是**已见字的未见图**，不是未见字。

**(b) 跨网格权重复用：可以载入，但零样本完全不可用。**

没有任何参数依赖 memory token 网格，所以 `s1`（64px / 256 token）的权重
以 `strict=True` 载入 128px / 1024 token 模型时 **missing 0 / unexpected 0**。
但同一份权重在 96 张 Ext J 上 **top-1 与 beam-4 都是 0.0000**。
进一步把 1024 个 memory token 平均池化回 16×16（与 64px 模型相同的物理覆盖）后
**仍然是 0.0000**，所以原因既不是 token 数、也不是解码器的索引方式，
而是**编码器特征的感受野变了**（窗口 8 个 patch：64px 覆盖半个字，128px 只覆盖四分之一个字）。
结论：更高分辨率只能重新训练；而且下次换分辨率必须同时调 `--enc-window`（见 4.2）。

为此新增 `--init-from`（只载权重、不载优化器/scheduler/step/epoch），
由 `tools/train_gen.py:load_weights_into` 实现，架构不匹配时**报错而不是静默随机初始化**；
`tests/test_gen_contract.py` 覆盖「64 token 权重载入 256 token 模型逐位相等」
与「架构不符必须抛错」两条。

### 9.3 下一步优先级

**2026-10-29 重排：位置修复正在跑（第 1 条），而 §6.5 的错误分类把「重排」这条从第 5 位压到后面
——errors 里只有 24.6% 在 beam 里有正确答案，重排最多值 8.5 点。**

1. **`--enc-pos`（`pos1`，正在跑）。** 编码器没有绝对位置，memory 是 multiset，
   墨迹换位置模型看不见（§4.6，已在真实权重上复测）。配置与 `s2k` 完全相同，只多这一个 flag，20 epoch。
   脚本 [`../tools/run_pos1_watchdog.ps1`](../tools/run_pos1_watchdog.ps1)（带自动续跑，
   因为第一次启动时进程在 epoch 2 无 traceback 静默死亡）。
   **进度**：epoch 3 `EXT J raw 0.6100 / rt 0.7100 / beam-4 0.6950`
   （`s2k` 同 epoch 的训练器口径是 0.5800）。判据：全集 `either` 是否高于 `s2k_best`。
2. **部件识别，而不是位置。** §6.5 说 `parts_substituted` 占错误 66%。
   这一类的直接杠杆是**编码器看得更细/更广**：`--enc-window 16`（窗口 2×，算力注意力部分 4×，
   128px 下窗口从四分之一字变成半个字）或 `--enc-width 320`。两者都要降 batch，
   先跑 `--enc-window 16` 因为它改的是「相对关系」而不是容量，能和位置修复正交归因。
3. **罕见结构。** ⿳ 5/5 全错、⿺ 0.278。这是数据分布问题（训练集里这三元/包围结构占比低），
   不是模型容量问题——`fit 0.9850` 说明同分布已接近饱和。
   要做就在数据侧：给 ⿳/⿺/⿸ 类结构过采样，或换 `--multi-ref` 之外的重加权。
4. **看过拟合拐点。** `s2k` 在 epoch 26 之后 Ext J 回落而 `fit` 仍升（§6.2）。
   训练器现在同时打印 raw 与 rt，并且 Ext J 切片已改为按 seed 随机（§2.4），
   所以早停判据可以直接用日志里的 `EXT J`（raw）。
5. **排序空间 8.5 点**（`s2k_best` 前 600 行：top-1 0.655 → beam-4 0.740），
   而错的 207 张里只有 24.6% 在 beam 里有正确答案（§6.5）。
6. **数据侧**：同分布已接近饱和（`fit 0.9850`，`beam-4 fit 1.0000`），
   所以新增数据只有带来**新字符/新风格/罕见结构**才有价值。`data_fonts` 的 `images` 目录是空的，不可用。
7. **词表/文法的天花板已经排除**：`temp/vocab_ceiling.py` 实测 Ext J 的
   gold 串 **0/4,405** 出现 `<UNK>`、**0/4,405** 文法不可达，
   可达上限 **1.0000**。所以剩余误差全部是模型问题，不是表达能力问题。
   但**度量**的天花板没有排除：8.7% 的标签在 `gly_raw` 口径下不可达（§2.5），
   这就是为什么对外口径改成 `either`。

### 9.4 已排除的可能性（省得再查一遍）

| 假设 | 实测 | 出处 |
| ---- | ---- | ---- |
| 词表缺 Ext J 需要的叶子 | 0/4,405 出现 `<UNK>` | `temp/vocab_ceiling.py` |
| 文法挡住了合法 gold | 0/4,405 不可达 | 同上 |
| 训练集泄漏进 Ext J | 0（字/图/码位三重检查） | §9.2(a) |
| 高分辨率可以靠热启动 | 不能，零样本 0.0000 | §9.2(b) |
| 渲染/图库重组来重排 beam | 连**正确** IDS 的自相似度只有 0.03–0.13（布局框与字形不符） | `HISTORY.md` §5.3 |

### 9.5 关于「100% 正确」这个目标

先说结论：**在 Ext J 上不存在能到 1.0000 的路线图，但有可以量化的天花板，
而现在的误差里没有一个百分点是「测量工具造成的、本该白拿的」。**

把上限一层层拆开（`s2k_best`，Ext J 前 600 行）：

| 层 | 值 | 剩下的东西 |
| -- | -- | ---------- |
| 词表 / 文法可达性 | 1.0000 | 0/4,405 出现 `<UNK>`，0/4,405 文法不可达（§9.3-7） |
| `either`（当前最好模型） | 0.7417 | **25.8% 是真错**（§2.5） |
| beam-4 `either` | ≈0.81（600 行 beam 0.740，加 token 格约 +0.07） | 只有 **24.6%** 的错误能在 beam 里找到正确答案（§6.5） |
| 同分布上界（`fit`） | 0.9850（string）/ beam 1.0000 | 模型已经能把它见过的东西全写对 |

所以剩下的 26 点是**纯粹的感知误差**：模型在没见过的字上认错部件。
这不是重排、不是文法、不是度量能救的（重排最多 8.5 点，且渲染重排在布局精度
提上来之前不可用，见 §9.4）。要到 100% 意味着：

1. 每个平均 7.5 个叶片全部认对（整字 ≈ p^n，p 需要 ≈0.999）；**目前 p 大约 0.96**；
2. 而且要在 **43% 是 B/V 变体、训练区只占 6%** 的风格分布上做到（这是 HISTORY §5.3
   在闭集路线上量到的 Ext J 与训练区的真正差别，同一条结论对生成式路线同样成立）。

可操作的路线只有一条：**提高感知**——更多位置信息（正在跑）、更大感受野/容量、
以及**新风格的新数据**。任何声称「换个解码器就到 100%」的说法都与 §6.5 的数字矛盾。

---

## 附录：本文关键数字出处

| 数字 | 出处 |
| ---- | ---- |
| 往返率 0.7675 | `tools/target_set.py` 的 `token_roundtrip`，307/400 |
| 文法可达性 95→1 / 1→0 | 逐条过 `IdsGrammar.advance` + `complete` |
| 文法收益 0.5675 vs 0.1425 | `s3_best.pt`，400 张 Ext J |
| **§6.1 全集四模型对照** | `tools/eval_all.py`，4405 张、beam 4；日志 `temp/gen/full_eval_refs.log` / `full_eval_base.log` |
| **§2.5 的 2×2 表与 0.7417** | `tools/metric_audit.py --dump temp/gen/tax600_s2k.jsonl`（`s2k_best` 前 600 行） |
| **§2.5 单射检查（4405→4298）** | `tools/metric_audit.py --injective` |
| **§6.5 错误分类表** | `tools/error_taxonomy.py --checkpoint temp/gen/s2k_best.pt --max-samples 600`，dump `temp/gen/tax600_s2k.jsonl` |
| **raw / rt 口径差（同批预测）** | `temp/metric_gap.py`，`s2k_best` 前 200 张 |
| **head-200 子集偏差** | 同上脚本 vs 全集；表见 §2.4 |
| ms/样本与显存峰值 | `temp/probe_tokens.py`（`torch.cuda.max_memory_allocated()`）+ `temp/bench_ds.py` |
| 跨分辨率零样本 0.0000 | `temp/grid_diagnosis.py`，96 张 Ext J，raw 与池化后各一次 |
| `s2k` 全部曲线 | `temp/gen/s2k.log`（e1-e2）、`temp/gen/s2k2.log`（e3-e28） |
| 58 epoch 曲线 | `temp/gen/night1b.log` |
| 标签数 / 词表大小 | 训练启动打印 |
| 划分无泄漏 | `train_gen.py:836` 的过滤 + `seed 11` shuffle 复算（§9.2a） |
