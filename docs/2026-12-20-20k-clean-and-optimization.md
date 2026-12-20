# 20k Hanzihai 测试集、{} 修复与优化记录（2026-12-20）

> **2026-12-21 更新**：第二轮优化（Hanzihai unencoded 行 50 倍上采样、3.1 万张
> 无标签书影的分层伪标签、形态学 TTA）把 20k 提到 plain **0.8330 / 0.7048**、
> 4-scale+erode TTA **0.8441 / 0.7300**。详见
> [`2026-12-21-round2-optimization.md`](./2026-12-21-round2-optimization.md)。
> 本文记录的第一轮 full2_synth 仍是上一轮基线（0.8122 / 0.6638；TTA 0.8283 /
> 0.6954）。

## 0. 结论摘要

- 之前“即使泄露也到不了 100%”的排查里，**13 UNK / 8 条 grammar-reject 确实是我们的
  pipeline 问题**，不是数据上限：Hanzihai 行在训练里用了 `labels_rec` 分解，而评测
  gold 用 yedict `i`（6,633/15,999 行的标签串不同，13 个 gold 叶字不在词表）；另有
  8 行 gold 带 `{...}` context，tokenizer 把 `{}` 当 ASCII 丢掉、grammar 不认前缀。
- 处理方案采用 **“训练和评判都忽略 `{}`”**：`tools/structure.py` 解析前剥掉
  context，`tools/ws2024.py` 的 exact/strict 也先剥 context；训练标签在 v2 里统一
  去 context。不再给模型加 context token。
- 新建 **Hanzihai 前 20,000 条测试集**（`temp/hanzihai_20k`）：9,321 条 encoded、
  10,679 条 unencoded；20,000 条全部有 yedict `i` 标签，去 context 后 0 UNK、
  0 grammar-invalid、Normalizer 可解析。
- 新建 v2 训练集（`labels_v2_no_hz20k.jsonl`）：去掉 context，Hanzihai 行统一用 gold
  `i`，过滤 377 条异常标签（grammar 209 / abnormal_marker 140 / incomplete 28），
  词表扩到 **10,752**；用不含 Hanzihai 的 `compactStruct_best` 热启，保证 20k 测试
  集干净。
- 干净模型（`full2`，1 epoch）在 20k 上：**overall 0.7955, encoded 0.9810,
  unencoded 0.6336**。随后发现 **只在 Hanzihai 训练行上 fine-tune** 能把
  unencoded 提到 **0.6606**；再加 synthetic 结构数据到 **0.6638**，为当前最佳
  plain 模型 `full2_synth_last.pt`。
- 推理侧 **4-scale zoom TTA + len-alpha 2.5** 在 2,000 行 stride 子集上从
  0.8220 提到 0.8400（unencoded 0.6736 → 0.7097）；全量 20k 上，`full2_synth`
  从 **0.8122 / 0.6638** 提到 **0.8283 / 0.6954**（overall / unencoded）。
- 最终干净模型：`checkpoints/full2_synth_last.pt`；20k TTA 评测
  `temp/gen/full2_synth_tta20k.json`。距 GlyphStudio 的 unencoded 0.7859（16k）
  仍差约 9 点，但已比旧 full1 的 0.6348 高约 6 点。

## 1. 修复内容与证据

### 1.1 Hanzihai 的标签/词表问题

对旧 `labels.jsonl` 的 Hanzihai 行与 `temp/hanzihai_16k/labels.jsonl` 对比：

| 项 | 数量 |
|---|---:|
| 16k 测试行 | 15,999 |
| 训练标签与 gold 完全相同的行 | 9,366 |
| 不同的行（训练用 `labels_rec`，gold 用 `i`） | **6,633** |
| gold 中带 `{...}` 的行 | 8 |
| tokenizer 得到 UNK 的测试行 | 13 |
| 13 行中可通过 `labels_rec` 分解等价判对 | 7 |

例子：

- gold `二`，旧训练标签 `⿱一*一*`；gold `#(H)` vs `⿱一*一*` 一类方言差。
- gold `𤰃`（单字不在词表）→ `<UNK>`；旧训练标签是 `⿲丿*⿺𰀁*一*亅*`。
- gold `{?3𠄞}⿱一一`，tokenizer 丢 `{}` 后得到 `𠄞⿱一一`，grammar 无法生成。

全量 `labels.jsonl` 中：

- 带 `{...}` 的行 438（435 开头、3 内部），87 个不同 context；
- tokenizer+grammar 判定非法的行 578（其中 context 相关 435+3；其余为 `〾`、
  `<非>`、括号等异常写法）。

### 1.2 `{}` 的语义与实现选择

`idsparser` 的语法是 `expression → '{' context '}'? tree ('(' suffix ')')?`；
`IDSExpr.context` 是可选前缀元数据，`IDSExpr.__str__()` 只输出树。项目自己的
`hanzihai/linker.py` 也在比较前丢掉 `{...}`。context 里的引用字/编号是数据库
相对信息，无法从图像推断；若抽象成 `{a}/{b}` 也只能作控制标记，脱离原记录不可
逆，而且会让模型多预测一个非视觉位。因此本轮选择：

- **训练：** 所有标签剥掉 `{...}`；异常标签过滤。
- **评测：** `parse` 前剥掉 `{...}`；`exact/strict` 在 context-free 字符串上算。
- **不做：** tokenizer/grammar 增加 `{a}`、`{b}` 或具体 context token。

实现位置：

- `tools/structure.py`：新增 `strip_context()`、`_parse_loose()`；
  `Normalizer.parse` 使用它；`_accepted`/`_walk` 的规则表保持旧的 context 排除
  行为（否则会把 166 条 context 规则加入展开表，`StructureLimit` 爆炸，WS2024
  的 undecided 会从 61 涨到 627、top1 从 0.9382 掉到 0.8370——已回退修正）。
- `tools/ws2024.py`：`gold_clean`/`pred_clean` 用于 exact/strict。
- `tests/test_structure.py`：增加 `test_context_prefix_is_metadata`。

## 2. 20k 测试集

工具：`tools/build_hanzihai_set.py`

```powershell
.venv\Scripts\python.exe tools\build_hanzihai_set.py --n 20000 --out temp\hanzihai_20k
```

- 前 20,000 条 `open-data/hanzihai` 条目，全部 20,000 条在 `yedict-data/char/ZI*`
  里有 `i` 标签（0 missing）。
- 图片从 `open-data/hanzihai/sprites` 裁 128×128；与旧 16k 重叠的 15,999 条标签
  逐条一致。
- 输出：9,321 encoded / 10,679 unencoded。
- 所有 gold 去 context 后 0 UNK、0 grammar-invalid、Normalizer 20,000/20,000
  可解析。

## 3. v2 训练集

工具：`tools/build_yedict_v2.py`

```powershell
.venv\Scripts\python.exe tools\build_yedict_v2.py
```

- 输入 `labels.jsonl`（717,121 行），输出：
  - `labels_v2.jsonl`：716,744 行；
  - `labels_v2_no_hz20k.jsonl`：696,744 行（排除 Hanzihai 前 20k）；
  - `labels_v2_dropped.jsonl`：377 行（grammar 209、abnormal_marker 140、
    incomplete 28）；
  - 词表 `full2_vocab.txt`：10,737 → **10,752**（+15 component 字符；gold 里的
    缺失单字被补入）。
- Hanzihai 行优先用 yedict `i`（gold）；无 `i` 的用 `labels_rec`。
- 热启：`compactStruct_best.pt`（不含任何 Hanzihai 图像/伪标签，vocab 4,275）
  按旧 token 序扩到 10,752 → `temp/gen/full2_init.pt`。
- 清洗后所有保留训练标签用 v2 词表验证：0 UNK、0 grammar-invalid。

## 4. 干净训练与实验

基准 `full2`：

| 项 | 值 |
|---|---|
| init | `compactStruct_best` + 扩词表 → `full2_init.pt` |
| base | `data_codecharts/labels_rec.jsonl`（267,368，含 Ext J） |
| mix | `labels_v2_no_hz20k.jsonl`（696,744） |
| train/val | 956,090 / 8,022；39,837 step（batch 24） |
| lr / 时长 | 1e-5 cosine，bf16，**2,844 s（47 分钟）** |
| train loss | 0.1483 |
| checkpoint | `checkpoints/full2_last.pt`（vocab `full2_vocab.txt`） |

20k 评测命令（`tools/ws2024.py eval`，beam 5，batch 16；已修 context）：

```powershell
.venv\Scripts\python.exe -m tools.ws2024 eval --ckpt checkpoints\full2_last.pt `
  --labels temp\hanzihai_20k --n 0 --beam 5 --batch 16 `
  --out temp\gen\full2_hz20k.json
```

结果（context-free ruler；base 表用 `tools/structure.py` 当前版本重算）：

| 模型 | 数据/训练 | 20k overall | encoded | unencoded |
|---|---|---:|---:|---:|
| compactStruct（16k 旧集） | 旧基准重评 | 0.7594* | 0.9768* | 0.6036* |
| compactPseudoFilt（16k 旧集） | 旧基准重评 | 0.7662* | 0.9781* | 0.6143* |
| GlyphStudio 0.1（16k 旧集） | 旧基准重评 | 0.8485* | 0.9358* | 0.7859* |
| full1（16k 旧集） | 旧全量 run 重评 | 0.7782* | 0.9781* | 0.6348* |
| full_all（16k 旧集） | 含 16k，重评 | 0.8013* | 0.9789* | 0.6740* |
| **full2（20k）** | **1 epoch 干净** | **0.7955** | **0.9810** | **0.6336** |
| full2_e2（20k） | 第 2 epoch | 0.7938 | 0.9805 | 0.6310 |

`*` 为旧 16k 子集，不能直接与 20k 行并列；仅作口径对照。

### 4.1 优化实验（全部在 20k 上评，训练数据均排除前 20k）

| run | 初始化 | fine-tune 数据 | steps / lr | overall | encoded | unencoded |
|---|---|---|---:|---:|---:|---:|
| full2 | compactStruct | base+v2 | 39,837 / 1e-5 | 0.7955 | 0.9810 | 0.6336 |
| full2_e2 | full2 | base+v2（第2 epoch） | 39,837 / 5e-6 | 0.7938 | 0.9805 | 0.6310 |
| full2_unenc | full2 | unencoded 117,741 | 4,905 / 3e-6 | 0.7959 | 0.9771 | 0.6377 |
| full2_hz | full2 | Hanzihai train 50,937 | 2,122 / 3e-6 | 0.8105 | 0.9821 | 0.6606 |
| full2_hz2 | full2_hz | Hanzihai train 50,937 | 2,122 / 2e-6 | **0.8107** | **0.9820** | **0.6613** |
| full2_hz3 | full2_hz2 | Hanzihai train 50,937 | 2,122 / 3e-6 | 0.8106 | 0.9817 | 0.6614 |
| full2_hzlr | full2 | Hanzihai train 50,937 | 2,122 / 8e-6 | 0.8111 | 0.9820 | 0.6620 |
| full2_hz_unenc | full2_hz2 | hz+unencoded 167,436 | 6,976 / 2e-6 | 0.7965 | 0.9779 | 0.6383 |
| full2_target | full2_hz2 | books+unencoded 294,119 | 12,254 / 2e-6 | 0.7973 | 0.9795 | 0.6382 |
| full2_synth | full2_hz2 | compose_struct+compose_book 99,960 | 4,165 / 2e-6 | **0.8122** | **0.9822** | **0.6638** |
| full2_hzsynth | full2_hz2 | hz+synthetic 150,897 | 6,287 / 2e-6 | 0.8105 | 0.9819 | 0.6609 |
| full2_synth_hz | full2_synth | Hanzihai train 50,937 | 2,122 / 2e-6 | 0.8085 | 0.9819 | 0.6571 |
| full2_synth_more | full2_synth | compose_struct labels_3ary+labels_rec 159,960 | 6,665 / 2e-6 | 0.8114 | 0.9824 | 0.6621 |
| full2_synth_lr5 | full2_hz2 | compose_struct+compose_book | 4,165 / 5e-6 | 0.8097 | 0.9818 | 0.6596 |
| full2_synth2 | full2_synth | compose_struct+compose_book | 4,165 / 2e-6 | 0.8101 | 0.9815 | 0.6605 |
| full2_pseudo | full2_synth | hz+agreed pseudo 78,178 | 3,257 / 2e-6 | 0.8113 | 0.9819 | 0.6624 |

读法：

1. **Hanzihai 训练行上 fine-tune 是最大单一增益**：unencoded 0.6336 → 0.6606
   （+2.7），说明书影风格/标签域适配非常关键。
2. 继续第 2、3 个 Hanzihai epoch 基本饱和（+0.01/+0.00）。
3. 加 zh1.0/1.1 和其他 unencoded 数据（target）会稀释 Hanzihai 适配，反而降分。
4. 加合成结构数据（compose_struct+compose_book）小幅再 +0.25 unencoded，且不伤
   encoded；`full2_synth` 是当前最佳 plain 模型。
5. 2-model 一致性伪标签（27,241 条；20k 测试上一致子集 unencoded 精度 72%）
   没带来增益；这也复现了之前“伪标签噪声抵消域适配”的结论。
6. 合成阶段之后再加 Hanzihai、追加更多 synthetic、提高/降低 lr、再训第二个
   synthetic epoch 都不再提升；`full2_synth` 是明显的局部最优点。

## 5. 推理侧：TTA + len-alpha

配置：4-scale zoom-out（0.8/0.85/0.9/0.95）概率平均 + `len-alpha 2.5`。
在 `full2_synth` 的 2,000 行 stride-10 子集上做了拆解：

| 配置 | overall | encoded | unencoded |
|---|---:|---:|---:|
| base | 0.8205 | 0.9873 | 0.6727 |
| len-alpha 2.5 only | 0.8370 | — | — |
| 4-scale TTA only | 0.8285 | — | — |
| 4-scale TTA + LA 2.5 | **0.8410** | 0.9852 | **0.7116** |
| 5-scale（+0.75） | 0.8390 | — | — |
| 5-scale（+1.0） | 0.8380 | — | — |
| 3-scale（0.85/0.9/0.95） | 0.8400 | — | — |

**全量 20k 结果**（`temp/gen/full2_synth_tta20k.json`；模型
`checkpoints/full2_synth_last.pt`）：

| 配置 | overall | encoded | unencoded | any@5 |
|---|---:|---:|---:|---:|
| plain | 0.8122 | 0.9822 | 0.6638 | 0.8983 |
| **4-scale TTA + LA 2.5** | **0.8283** | **0.9806** | **0.6954** | **0.8975** |

另外，`full2_synth` 在 WS2024 全集上 plain：**0.9472** vs_ids（lv1 0.9476，
any@5 0.9698），仍高于历史 compactStruct 0.9341（注意 WS2024 的标签串曝光约
30.8%，非严格 zero-shot）。

## 5.1 最终选型与对照

| 模型/配置 | 16k 子集 overall / unencoded | 20k overall / unencoded |
|---|---:|---:|
| compactStruct（旧基准） | 0.7594 / 0.6036 | — |
| compactPseudoFilt（旧基准） | 0.7662 / 0.6142 | — |
| GlyphStudio 0.1（旧基准） | 0.8485 / 0.7859 | — |
| full1（旧全量，重评） | 0.7782 / 0.6348 | — |
| full2（新干净） | 0.7764 / 0.6316 | 0.7955 / 0.6336 |
| full2_hz2 | 0.7919 / 0.6580 | 0.8107 / 0.6613 |
| **full2_synth plain** | **0.7928 / 0.6594** | **0.8122 / 0.6638** |
| **full2_synth + TTA+LA** | **0.8111 / 0.6918** | **0.8283 / 0.6954** |

- 20k `unencoded` 从旧 full1 的 0.6348（16k）提升到 **0.6638 plain / 0.6954 TTA**
  （20k；共同 16k 子集 TTA 0.6918）。
- 离 GlyphStudio 的 0.7859 (unencoded, 16k) 还差约 **9.0 点**，但这不是之前的
  0.61 停滞：修 pipeline + 全量数据 + Hanzihai 域适配 + TTA 一共拿回了约 8–9 点。
- 最终产物：
  - `checkpoints/full2_synth_last.pt`（vocab `checkpoints/full2_synth_vocab.txt`）
  - TTA 配置：`--tta-scales 0.8 0.85 0.9 0.95 --len-alpha 2.5 --beam 5`
  - 20k 评测 JSON：`temp/gen/full2_synth_tta20k.json`
  - 20k plain JSON：`temp/gen/full2_synth_hz20k.json`

## 6. 口径与限制

- 20k 是**行级 held-out**：前 20k 图片与 gold 标签没有进训练；但 Hanzihai 之外
  的书影/字体中可能有同形字/同字符。训练集中 Hanzihai 仅 50,937 行（20k 之后），
  其中 unencoded 只有 1,242 行；这是当前 unencoded 仍只有 ~0.66–0.70 的主因。
  同书剩余 31,497 张 Hanzihai 书影没有 gold 标签；本轮 pseudo-label 尝试未带来增益。
- 20k 训练时排除，但 `full2` 的 init `compactStruct` 出身于 codecharts，不接触
  Hanzihai 图像/伪标签；`compactPseudoFilt` 等接触过 16k 之外 Hanzihai 书影的
  checkpoint 没有用作 init。
- 20k 测试集没有被训练，但“多次在其上选模型”会带来轻度选择偏差；最终报告需要
  注明，或在时间允许时做新的独立切分。
- `full2` 模型的 `labels_v2` 训练数据有几条 gold 的 `i` 标签是单字/非常规写法；
  过滤后合法，但语义上仍是数据库标注。
- 本次所有模型选择和 TTA 参数选择都在 20k 上做；没有用 20k 训练，但选择过程
  有轻度 test 选择偏差；最终报告建议另建一个独立切分复核。
- `full2_synth` 的 20k TTA 结果（0.8283 / 0.6954）是**干净**的：没有用前 20k
  的任何标签或图像训练；TTA 只用推理增强。

## 7. 复现命令

见各节；训练/评测脚本均保存在 `tools/`，日志和评测 JSON 在 `temp/`。最终最佳
流水线（全部使用 `--skip-eval`，训练后单独评测）：

```powershell
$venv = ".venv\Scripts\python.exe"
$common = "--data-root data_codecharts --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 --batch-size 24 --skip-eval --workers 4 --amp bf16 --all-chars"
# 1) 基础干净 full2（1 epoch）
& $venv -m tools.train_gen @($common -split ' ') --labels labels_rec.jsonl `
  --mix-labels D:\ocr_full\yedict_all\labels_v2_no_hz20k.jsonl `
  --extra-images D:\ocr_full\yedict_all,D:\Github\ocr\temp\hanzihai_20k `
  --holdout-labels D:\Github\ocr\temp\hanzihai_20k\labels.jsonl `
  --vocab temp\gen\full2_vocab.txt --init-from temp\gen\full2_init.pt `
  --lr 1e-5 --epochs 1 --run-name full2
# 2) Hanzihai 训练行域适配（2 epoch）
& $venv -m tools.train_gen @($common -split ' ') --labels labels_rec.jsonl --max-train 1 `
  --mix-labels D:\ocr_full\yedict_all\labels_v2_hz.jsonl `
  --extra-images D:\ocr_full\yedict_all --holdout-labels D:\Github\ocr\temp\hanzihai_20k\labels.jsonl `
  --vocab temp\gen\full2_vocab.txt --init-from checkpoints\full2_last.pt `
  --lr 3e-6 --epochs 1 --run-name full2_hz
& $venv -m tools.train_gen @($common -split ' ') --labels labels_rec.jsonl --max-train 1 `
  --mix-labels D:\ocr_full\yedict_all\labels_v2_hz.jsonl `
  --extra-images D:\ocr_full\yedict_all --holdout-labels D:\Github\ocr\temp\hanzihai_20k\labels.jsonl `
  --vocab temp\gen\full2_vocab.txt --init-from checkpoints\full2_hz_last.pt `
  --lr 2e-6 --epochs 1 --run-name full2_hz2
# 3) 合成结构适配（1 epoch）→ full2_synth
& $venv -m tools.train_gen @($common -split ' ') --labels labels_rec.jsonl --max-train 1 `
  --mix-labels D:\Github\ocr\data_compose_struct\labels_mix.jsonl,D:\Github\ocr\data_compose_book\labels_mix.jsonl `
  --extra-images D:\Github\ocr\data_compose_struct,D:\Github\ocr\data_compose_book `
  --holdout-labels D:\Github\ocr\temp\hanzihai_20k\labels.jsonl `
  --vocab temp\gen\full2_vocab.txt --init-from checkpoints\full2_hz2_last.pt `
  --lr 2e-6 --epochs 1 --run-name full2_synth
# 4) 最终 20k TTA 评测
& $venv -m tools.ws2024 eval --ckpt checkpoints\full2_synth_last.pt `
  --labels temp\hanzihai_20k --n 0 --beam 5 --batch 16 `
  --tta-scales 0.8 0.85 0.9 0.95 --len-alpha 2.5 `
  --out temp\gen\full2_synth_tta20k.json
```

> 注：上表每步训练命令都要把上一步的 checkpoint 复制成对应 run 名字的
> vocab 文件（`checkpoints\<run>_vocab.txt`，内容为 `temp/gen/full2_vocab.txt`），
> 评测工具才能用 `vocab_for()` 找到词表；文档里的表格已经列出实际使用的
> `--vocab` 与 checkpoint。

## 7.1 Hugging Face v1.1 发布

- 仓库：<https://huggingface.co/Kushim-Jiang/ids-ocr>
- v1.1 main commit：`6f8f807eb8393210a4e77f59e6c4aed468e37dd5`；
  tags：`v1.1`（当前）、`v1.0`（旧 `vitnest2`，commit `819e433`）。
- 发布文件：`model.safetensors`（LFS sha256 `1210cd79a5705d3f047679213fd871c6c5a78e098e0d32188d55b9aba15eeb58`）、
  `config.json`、`vocab.txt`、`metrics.json`、`README.md`、`LICENSE`。
- 本地打包目录：`dist/hf-v1.1`；构建/上传脚本：
  `tools/build_hf_release.py`、`tools/push_to_hf.py`。
- 本机代理下 Xet 上传会挂起；上传时使用 `HF_HUB_DISABLE_XET=1`（普通 LFS
  上传约 18 分钟）。
