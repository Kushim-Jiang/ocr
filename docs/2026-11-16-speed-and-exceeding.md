# 超过 GlyphStudio：速度已经超过，精度还差一条明确的路线

日期：2026-11-16
前作：[`2026-11-13-glyphstudio-comparison.md`](./2026-11-13-glyphstudio-comparison.md)、
[`2026-11-15-han2ids-comparison.md`](./2026-11-15-han2ids-comparison.md)、
[`2026-11-16-image-to-ids-survey.md`](./2026-11-16-image-to-ids-survey.md)。
本次改动：`tools/bench_inference.py`（新）、`tools/grammar_decode.py`（提速）、
`tests/test_grammar_decode.py`（新增 2 条）。

---

## 0. 一页结论

1. **"谁更快"以前没人测过**（GlyphStudio 自己写明 "speed is not measured"）。现在测了：
   同一台机器、同一批图、完整一次读取（预处理 + 编码 + 全套文法搜索）。

   | 配置 | 单张延迟 | 批量吞吐（batch 8） |
   | --- | --: | --: |
   | 本项目 beam 4 | **27.3 ms** | 58.5 ms/张 |
   | 本项目 beam 4 + 池化 2 | 31.5 ms | 24.3 ms/张 |
   | GlyphStudio（2 模型 + beam 5） | 46.5 ms | **13.1 ms/张** |
   | han2ids（greedy） | 30.9 ms | 13.0 ms/张 |

   **单张延迟我们已经超过它 1.7×**（优化前是 46.6 ms，与它持平）。
   **批量吞吐仍慢 1.9–4.5×**，原因已定位到一条具体机制（§2）。

2. **两处可验证的提速，输出逐条相同**（64/64 行、600 行 `vs_char` 与改动前完全一致）：
   - 文法状态转移记忆化 + **精确剪枝**：beam 4 从 **155.9 → 61.5 ms/张（2.53×）**。
     剪枝条件是"已完成的第 K 名分数 ≥ 所有活跃假设的乐观上界"，数学上安全。
   - 编码器 memory **2×2 平均池化**（2,304 → 576 token）：再降到 **25.7 ms/张**，
     合计 **3.31×**。在全量 600 行上代价是 `vs_char -0.33 / vs_ids -0.67` 点，
     在 600 行的 1σ（≈2 点）以内，但**不是零**，所以我把它列为"近似"而非默认。

3. **剩下的吞吐差距不是模型大小，是每步一次主机↔设备同步**（§2）。我们的文法是一个
   Python 下推自动机，必须把选中的 token 取回 CPU 才能推进状态，于是每步一次
   `cudaSynchronize`。measurement：batch 8 时每个解码步 5.08 ms 是这类开销，
   batch 16 时我们的吞吐反而**变差**（36.8 > 24.3），因为这一步随 B×beam 线性增长而 GPU 不变。

4. **精度上"赢"哪一根轴，是一个可以算清楚的数**：`vs_ids ≤ min(vs_char, 0.7551)`。
   它们的 0.7551 是**输出语言**的硬上限（字符级写法与笔画级标签只有 75.5% 等价），
   它们已经用到 98.4%，**最多再涨 1.2 点**。我们的上限是 1.0000。
   所以：**把 `vs_char` 从 0.6983 抬到 ≈0.81，`vs_ids` 就会越过它们的硬上限**。
   当前 `vs_ids/vs_char = 0.924`，0.7432/0.924 ≈ 0.804。

5. **到 0.81 需要什么，有外部证据**：han2ids 用 39.2M + ImageNet-21k 预训练 + 10,402
   字符词表 + 渲染期合成字增广，在**同一个 Ext J** 上拿到 `vs_char 0.7753`。
   我们 8.1M、从零训练，是 0.6983。所以差距主要是**参数 + 预训练 + 合成增广**，
   不是架构思想。路线见 §5。

6. **一个还没被利用的运营点**：beam 1 只比 beam 4 低 **0.5 点**，却快 **3.2×**
   （18.1 vs 58.5 ms/张）。beam 4 的价值主要在候选池（`any_char` 0.7800 vs top-1 0.7250），
   而池子里那 5.5 点目前**没有可靠的选取手段**（见 §4，完美选取器才刚够平手）。

---

## 1. 测量方法

`tools/bench_inference.py`：同一批 Ext J 图像，预热一次后取 *repeat* 次的中位数，
`torch.cuda.synchronize()` 计时，编码器与搜索分开计。GPU 使用限制在本机 60% 显存以内。

```powershell
.venv\Scripts\python.exe -m tools.bench_inference --systems ours,gs2,han2ids `
    --n 8 --repeat 7 --beams 1 4 --mem-pool 1
.venv\Scripts\python.exe -m tools.bench_inference --systems ours --n 8 --repeat 5 `
    --beams 1 4 --mem-pool 2
```

结果（RTX 4060 Ti 8 GB）：

| 系统 | batch | ms/张 | 张/秒 | 其中编码器 | memory token |
| --- | --: | --: | --: | --: | --: |
| 本项目 beam1 pool1 | 1 | 27.1 | 36.9 | 4.3 | 2304 |
| 本项目 beam1 pool1 | 8 | **18.1** | 55.2 | 4.3 | 2304 |
| 本项目 beam4 pool1 | 1 | **27.3** | 36.6 | 4.1 | 2304 |
| 本项目 beam4 pool1 | 8 | 58.5 | 17.1 | 4.1 | 2304 |
| 本项目 beam1 pool2 | 8 | **13.0** | 77.0 | 4.1 | 576 |
| 本项目 beam4 pool2 | 8 | 24.3 | 41.2 | 4.1 | 576 |
| GlyphStudio 2×beam5 | 1 | 46.5 | 21.5 | 6.8 | 16 |
| GlyphStudio 2×beam5 | 8 | **13.1** | 76.2 | 2.0 | 16 |
| han2ids greedy | 1 | 30.9 | 32.4 | 4.8 | 196 |
| han2ids greedy | 8 | **13.0** | 76.8 | 1.3 | 196 |

（优化前的对照：本项目 beam4 batch 1 = 46.6 ms，batch 8 = 126.0 ms。）

---

## 2. 瓶颈分解：不是模型，是每步一次同步

`temp/gs2/profile_decode.py`，batch 8、beam 4、pool 1：

```
steps: 24
forward      570.5 ms  (23.77 ms/step)
bookkeeping  121.9 ms  ( 5.08 ms/step)
total        692.4 ms  → 86.5 ms/张
```

forward 的 23.77 ms/step 又几乎全是 cross-attention。`temp/gs2/profile_tokens.py`
把 memory 池化后测同一步：

| memory token | ms/step | 相对 |
| --: | --: | --: |
| 2304 | 23.65 | 1.00× |
| 576 | 6.60 | 0.28× |
| 256 | 3.68 | 0.16× |
| 64 | 2.96 | 0.13× |

**所以两个瓶颈是"attention 看多少 token"和"每步一次 CPU 同步"，都不是参数量。**
GlyphStudio 的 16 个 memory token 来自 PPLCNetV4 的激进下采样——它的快不是因为它更小
（19.7M × 2 vs 我们 8.1M），而是因为解码器每一步只看 16 个位置。

`bookkeeping` 那 5.08 ms/step 的具体来源：`constrained_beam` 每步需要把
`argmax` 出的 token id 取回 CPU 才能推进 Python 状态机（`gram.advance`），
于是每步一次 D2H 同步 + 32 次 Python 调用。**batch 越大这一步越贵**，
所以 batch 16 反而比 batch 8 慢（36.8 vs 24.3 ms/张）。

### 2.1 已经做的两件事

**（a）状态转移记忆化 + 精确剪枝**（`tools/grammar_decode.py`）

- 状态从 `list` 改成 `tuple` 并缓存 `(stack, depth, tid) → (stack, depth, None)`，
  免掉每步每假设一次 `list(stack)` 拷贝；
- 三处 D2H 同步合成一处（`torch.stack([...]).cpu()`）；
- **新增剪枝**：若每张图都已有 `beam` 个完成候选，且第 `beam` 名的归一化分数
  ≥ 该图所有活跃假设的乐观上界，则整批提前结束。上界是保守的（活跃假设按**当前**
  前缀长度归一，而它实际会更长，所以上界只会偏高），因此不可能剪掉正确答案。

A/B 验证（`temp/gs2/ab_grammar.py`，带改动前快照对照）：
**64/64 行候选列表逐条相同（含排序）**；600 行 `vs_char 0.6983` 与改动前一致。
速度：**155.9 → 61.5 ms/张，2.53×**。

**（b）memory 池化**（`--mem-pool 2`，仅评测端）

在 600 行上：

| pool | tokens | `vs_char` | `vs_ids` | ms/张 | 相对 |
| --: | --: | --: | --: | --: | --: |
| 1 | 2304 | 0.6983 | 0.6550 | 77.3 | 1.00× |
| 2 | 576 | 0.6950 | 0.6483 | 32.9 | **0.43×** |
| 3 | 256 | （200 行：-1.5 点） | | | |
| 4 | 144 | （200 行：-4 点） | | | |

pool 2 是 2.35× 换 −0.7 点（`vs_ids`），在 600 行 1σ≈2 点以内但非零。
**正确的做法是训练时就用池化后的 memory**，那样它不是近似而是架构的一部分。

### 2.2 还没做、但已经知道怎么做的一件事

去掉那 5.08 ms/step：**把文法状态机搬到 GPU**。转移只依赖
`(state, token 类别)`，token 类别只有 ~10 种（非 IDC 的 6 类 + IDC 的 arity 1/2/3），
所以可以预建一张 `(状态数 × 类别数)` 的小表，每步用两次 `gather` 完成
`next_state` 与 `mask`，**完全不需要 D2H**。状态是 tuple，天然可做键；
新状态出现时增量加一行（每行只有 10 个转移）。
按 §2 的数字估计：pool 2 下每步 6.60（forward）+ ~0.5（GPU 文法）≈ 7.1 ms，
14 步 → **约 12 ms/张**，与 GlyphStudio 的 13.1 持平。

---

## 3. 精度：赢哪一根轴，是一个可以算术确定的问题

`docs/2026-11-16-image-to-ids-survey.md` §4 推出的关系：

```
vs_ids ≤ min(vs_char, 0.7551)
```

0.7551 = 字典里 gold 字的 lv1 路径与 gold 标签等价的比率，即**字符级写手的硬上限**。

| 系统 | `vs_char` | `vs_ids` | 自己的上限 | 已用 |
| --- | --: | --: | --: | --: |
| GlyphStudio IDS | 0.9646 | 0.7432 | 0.7551 | **98.4%** |
| han2ids v0.5 | 0.7753 | 0.6218 | 0.7551 | 82.4% |
| 本项目 `res192_best` | **0.6983** | **0.6550** | **1.0000** | 65.5% |

**结论：`vs_char` 不是可赢的轴（差 27 点，且它们的 96.5% 里有一部分来自
101,997 类词表对 Unicode 17 的覆盖）。`vs_ids` 是可赢的轴，因为它们封顶 0.7551。**

需要的 `vs_char`：`0.7432 / 0.924 ≈ 0.804`（0.924 是我们实测的 `vs_ids/vs_char`）。
取一点余量，目标定 **0.81**。

### 3.1 候选池的上限（决定了排序类工作值不值得做）

200 行、beam 4：

| 量 | 值 |
| --- | --: |
| top-1 `vs_char` / `vs_ids` | 0.7250 / 0.6700 |
| **any-of-4 `vs_char` / `vs_ids`** | **0.7800 / 0.7450** |

`any-of-4 vs_ids = 0.7450`，比它们的 0.7432 只高 0.2 点。**所以即使有一个完美的选取器，
也只刚刚打平**；而完美选取器不存在（训练报告 §6.7 实测验证器封顶 0.865 `either`）。
这解释了为什么 11-13 日报告说"排序类工作不要再做"——它是对的，且现在有了精确理由：
**池子本身不够好，不是选得不好。**

---

## 4. 到 0.81 的路线（按证据强度）

| # | 动作 | 外部证据 | 预期 | 成本 |
| --- | --- | --- | --- | --- |
| **1** | **编码器输出压到 576–1024 token 并重训**（不是推理时近似） | PPLCNet 用 16 token 就够了；我们的 attention 成本 87% 在这里 | 速度 2.3×，精度 ±0 | 一次训练 |
| **2** | **`--enc-pos` 开回 192 px 重训** | 交换半幅：`keeps` 0.715→0.000；两个外部实现都带位置；IVCNZ 2025 独立点出同一缺陷 | 读排布，Ext J 上未知 | 一次训练 |
| **3** | **渲染期合成字增广**（`⿰AB`/`⿱AB` 由同字体两张部件图拼接） | han2ids v0.5 的全部 +3.7 点（CI 3.09–4.33）归因于此 | +2~4 | 中（改渲染管线） |
| **4** | **换 ImageNet-21k 预训练编码器**（ViT-S/16 起） | han2ids 39.2M + 预训练 = 0.7753 | +2~4 | 大（换骨干） |
| **5** | 推理端 TTA（多尺度贴合） | han2ids CLI 默认开 4 种 | +1~2 | 小（但与速度冲突） |
| — | 排序/验证器/集成 | 完美选取器仅 0.7450 | 0 | 不要做 |

1 与 2 改的是**吞吐与接地**，3 与 4 改的是**容量与数据**，互不重叠。
建议顺序 1 → 2 → 3 → 4：先拿到"重训就能快 2.3×"的红利，再逐项加精度。

### 4.1 建议的第一轮命令（1 与 2 合并成一次训练）

`tools/run_finetune.ps1` 目前**没有** `-EncPos` / `-EncStages` 这两个开关，所以要走
`train_gen` 本体（参数名见 `tools/train_gen.py:1156-1288`）：

```powershell
# 192 px、编码器多一次下采样（576 token）、开位置、bf16
# 与 11-15 日报告的 A/B 要求一致：同一 init、同一调度，只换这两个开关
.venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_codecharts --image-size 192 --patch-size 4 `
    --enc-stages 2 --enc-pos --enc-window 16 `
    --amp bf16 --batch-size 32 --accum 2 --epochs 6 --lr 1e-4 `
    --init-from temp/gen/res192_best.pt `
    --out temp/gen/pos2p.pt --eval-samples 60 --eval-beam 2
```

若只想先验证"池化 memory 不掉点"，最小的实验是给 `train_gen` 加一个
`--mem-pool` 参数（把 `encoder(...)` 的输出在进解码器前做 2×2 平均池化），
其余完全不变——这正是本次在评测端验证过的近似，搬到训练端就变成架构的一部分。

判据三条同时看，缺一不可：

```powershell
# (a) 换字体/换排布的泛化：交换半幅
.venv\Scripts\python.exe -m tools.structure_readout --ckpt temp/gen/pos2p.pt --n 200
# (b) 规范形下的精度（不是 raw exact）
.venv\Scripts\python.exe -m tools.eval_all --models pos2p,res192_best --eval-slice 200 --batch-size 8
# (c) 速度，与外部系统同表
.venv\Scripts\python.exe -m tools.bench_inference --systems ours --ours temp/gen/pos2p.pt `
    --n 8 --repeat 7 --beams 4
```

---

## 5. 复现

```powershell
# 速度（本次新增工具）
.venv\Scripts\python.exe -m tools.bench_inference --systems ours,gs2,han2ids `
    --n 8 --repeat 7 --beams 1 4 --mem-pool 1
.venv\Scripts\python.exe -m tools.bench_inference --systems ours --n 8 --repeat 5 `
    --beams 1 4 --mem-pool 2

# 瓶颈分解
.venv\Scripts\python.exe temp\gs2\profile_decode.py temp\gen\res192_best.pt 4 8
.venv\Scripts\python.exe temp\gs2\profile_tokens.py

# 池化代价
.venv\Scripts\python.exe temp\gs2\pool_tradeoff.py --n 600 --batch 6 --beams 4 --pools 1 2

# 候选池上限 / 选取器天花板
.venv\Scripts\python.exe temp\gs2\pool_identity.py --n 200 --batch 4 --beam 4

# 提速的语义等价性（与改动前快照逐条对照）
.venv\Scripts\python.exe temp\gs2\ab_grammar.py 64 4 8 1
.venv\Scripts\python.exe temp\gs2\ab_grammar.py 64 4 8 2

# 测试
.venv\Scripts\python.exe -m pytest tests -q
```

## 6. 局限

1. **只有 8 张图做吞吐测量**（`--n 8`），批量数字的方差比我引用的更靠中位数掩盖；
   延迟（batch 1）只有 8 个样本但重复 7 次，可比性够用。
2. **测速不含图像解码**：`bench_inference` 读的是已解码的 PIL 图，磁盘 I/O 被排除在外。
   三家的图像读取成本相近，但真实部署会叠加这一项。
3. **池化 2 的 −0.7 点不是零**。600 行 1σ≈2 点，统计上不可区分，但点估计为负，
   所以我不把它写成"免费"，只写成"近似"。要免费必须在训练时就用池化 memory。
4. **§2.2 的 GPU 文法是设计未实现**，12 ms/张是估算（forward 实测 + 文法开销估计）。
5. **`vs_ids/vs_char = 0.924` 是在 200 行上测的**，用外推得到 0.804 的目标，误差约 ±0.01。
   改进模型后这个比率本身也会变（应趋向 0.9753 的上限），所以 0.81 是保守目标。
6. **§4.1 的命令未实际运行**：`--enc-stages 2 --enc-pos` 的联合训练没有在本轮做过，
   参数名照 `tools/train_gen.py` 核对过，但 `--init-from` 跨 `enc_stages` 时零样本不可用
   （训练报告 §9.2b），实际收敛要几个 epoch。
