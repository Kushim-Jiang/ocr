# IDS OCR 训练报告

**日期**：2026-10-26
**范围**：图像 → 模型生成 IDS 串（生成式路线）的结构、训练方法、实测效果、已知缺陷与下一步。
**替代**：[`2026-10-26-status-report.md`](./2026-10-26-status-report.md) 的结论部分已过时（那份写于当天上午，当时还没找到下面第 6 节的杠杆），但其第 3 节的非神经网络路线实测仍然有效。
**长历史**：[`../HISTORY.md`](../HISTORY.md)，本文只保留可操作的部分。

---

## 0. 一页结论

1. **唯一被证实的强杠杆是「解码器能交叉注意到的空间位置数」（memory token 数）**，不是 loss、不是候选重排、不是像素分辨率。

   | memory token | 编码器配置 | 参数 | 达到 Ext J ≈0.60 所需 epoch |
   | ------------ | ---------- | ---- | --------------------------- |
   | 4 | 4 stage Swin 金字塔 | 52.5M | **58** |
   | 16 | 3 stage | 25.0M | **~13** |
   | **256** | **1 stage 扁平，width 256** | **8.1M** | **4** |

   token ×64，epoch ÷14，参数还少 6.5 倍。

2. **当前最好模型 `s1`**：64px 输入、256 token、8.1M 参数，epoch 4 时
   Ext J **0.6050**（glyph 等价口径，n=200）、**beam-4 命中 0.7900**。

3. **度量的坑比模型的坑更致命**。字符串口径有 **0.7675 硬上限**，把度量上限当成模型上限，
   曾导致连续数天的错误结论。任何实验必须同时报 `glyph-equiv` 和 `token-exact`（第 2 节）。

4. **新增代码必须有测试**。本线程修掉的 8 个缺陷里有 5 个是「参数被静默忽略」类，
   行为正确但数值完全不动，只有测试或打印指纹才能发现。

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

## 2. 度量：三个口径，绝对不能混用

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

**关键参数 `stages`**：决定输出网格大小 = memory token 数。

| 配置（64px，patch 4） | 输出网格 | memory token |
| --------------------- | -------- | ------------ |
| `stages=4`（历史默认，金字塔 `(2,2,6,2)`） | 2×2 | **4** |
| `stages=3` | 4×4 | 16 |
| `stages=2` | 8×8 | 64 |
| `stages=1` | 16×16 | **256** |

stage 越少，**token 越多而且越快**（少一整个 stage 和 merge）。
代价是宽度不再倍增，所以要显式给 `enc_width`（见 5.4）。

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

---

## 6. 效果

### 6.1 同口径对照（同一评测循环、同一 n=200 Ext J、同一 beam=4）

| 模型 | memory token | 参数 | epoch | fit | in-domain | **EXT J** | beam-4 EXT J |
| ---- | ------------ | ---- | ----- | --- | --------- | --------- | ------------ |
| `night1` | 4 | 52.5M | 58 | 0.7650 | 0.6450 | **0.5800** | 0.7050 |
| `s3` | 16 | 25.0M | 12 | 0.8200 | 0.6750 | **0.5900** | 0.7300 |
| **`s1`** | **256** | **8.1M** | **4** | 0.8300 | 0.7850 | **0.6050** | **0.7900** |

`s1` epoch 4 的完整指纹：

```
fit(train imgs) 0.8300 [strict 0.7850] n=200
in-domain      0.7850 [strict 0.7450] n=200
EXT J          0.6050 [strict 0.3700] n=200
token-exact    fit 0.7850 | in-domain 0.7450 | EXT J 0.3700
beam-4 命中     fit 0.9450 | in-domain 0.9100 | EXT J 0.7900
teacher-forced whole-seq 0.7000, token 0.9716 | free-running 0.7850
encoder spread 0.0796
```

全量集上的参考数字：`night1_best.pt` 在 4,405 张 Ext J 上 glyph-equiv **0.6120**；
`s3_best.pt` 在 400 张上 0.5550（旧文法）/ 0.5375（新文法）。

### 6.2 学习曲线

`EXT J glyph-equiv`（n=200）：

| epoch | night1（4 tok） | s3（16 tok） | s1（256 tok） |
| ----- | --------------- | ------------ | ------------- |
| 2 | — | 0.2900 | 0.4500 |
| 4 | — | 0.4700 | **0.6050** |
| 6 | — | 0.5200 | — |
| 8 | — | 0.5500 | — |
| 12 | — | 0.5900 | — |
| 58 | 0.5800 | — | — |

结论很干净：**token 数每翻 4 倍，「到同一点」的 epoch 数就砍一个数量级。**
反过来看，58 个 epoch 的 4-token 模型（0.5800）还不如 4 个 epoch 的 256-token 模型。
这解释了 `HISTORY.md` 5.8 里那一整排「改 loss / 改解码 / 加噪声 / 换 beam」为什么全部无效：
它们都在修一个本来不缺的部分。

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
> 其中一部分（尤其是 beam 重排类）值得在 256-token 模型上重新测一次，
> 因为当前 `beam-4 0.7900` 与 `top-1 0.6050` 之间有 **+18.5 点的空档**。

---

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

另外两个工具级问题：`tools/eval_gen.py` 不读 checkpoint 的 `enc_stages`（导致 `s3_best.pt` 根本加载不了），
`tools/check_grammar_reach.py` 的 `reachable()` 把 `<EOS>` 喂给 `advance()`（导致报告「全部标签不可达」）。
两者都已修。

---

## 8. 复现与验证

```powershell
# 全部测试（175 passed, 11 skipped）
.venv\Scripts\python.exe -m pytest tests -q

# 只用项目虚拟环境，系统 python 没有 torchvision
.venv\Scripts\python.exe -m ruff check model\ tools\

# 单独评测一个 checkpoint（必须给 --vocab）
.venv\Scripts\python.exe -m tools.eval_gen `
  --checkpoint temp/gen/s1_best.pt --vocab temp/gen/s1_vocab.txt `
  --splits extj --max-samples 400 --beam 4 --batch-size 32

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

### 9.1 正在跑（截至本文写作）

| 阶段 | 配置 | 目的 | 窗口 |
| ---- | ---- | ---- | ---- |
| A | `s1` 续训，256 token | 探 256 token 的上限 | 至 18:00 |
| B | 1024 token（128px, patch 4, `(6,)` w256, B=40 × accum 2） | 下一个 4 倍 | 18:00 → 次日 09:00 |

串联脚本 [`../tools/run_night2.ps1`](../tools/run_night2.ps1)，日志
`temp/gen/chain.log` / `s1b.log` / `s2k.log`。

选 128px 而不是 64px+patch2：同样 1024 个 token、同样的模型算力，
但每个 patch 内有 4 倍像素，信息严格更多；`data_hi` 已有 384px 渲染，无需重做数据。

### 9.2 下一步优先级

1. **1024 token 的结果**。若继续涨，就继续翻倍（`--enc-stages 1` + 更大图 / 更小 patch）。
2. **把 beam 里的 18.5 点拿回来**。`beam-4 0.7900` vs `top-1 0.6050`，
   说明近两成的 Ext J 正确答案已经在候选里、只是排序错了。
   这是当前最大的一块「免费」空间，且与 token 数正交。
   仓库里已有 `tools/train_verifier.py`、`tools/eval_ensemble.py`、`tools/refine_decode.py`
   的骨架，值得在 256-token 模型上重做一次重排实验——`HISTORY.md` 5.11 里那张
   「不要重复」表是在 4-token 模型上得出的，判别力不足的结论不能直接外推。
3. **数据侧**：同分布已接近饱和（`fit 0.83`，`beam-4 fit 0.945`），
   所以新增数据只有带来**新字符/新风格**才有价值。`data_fonts` 的 `images` 目录是空的，不可用。
4. **对 1.0 的判断**：Ext J 目前 0.6050，且曲线还有斜率。
   从 token 数这个杠杆的回报看，先把表征推到够用，再解决排序，是唯一有希望的顺序。

---

## 附录：本文关键数字出处

| 数字 | 出处 |
| ---- | ---- |
| 往返率 0.7675 | `tools/target_set.py` 的 `token_roundtrip`，307/400 |
| 文法可达性 95→1 / 1→0 | 逐条过 `IdsGrammar.advance` + `complete` |
| 文法收益 0.5675 vs 0.1425 | `s3_best.pt`，400 张 Ext J |
| token 数对照表 | `tools/train_gen.py` 同一评测循环，n=200 |
| ms/样本与显存峰值 | `torch.cuda.max_memory_allocated()`，batch 扫描 |
| 58 epoch 曲线 | `temp/gen/night1b.log` |
| 标签数 / 词表大小 | 训练启动打印 |
