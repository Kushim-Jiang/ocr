# 今晚训练前的决策：把每一根杠杆先量出符号

日期：2026-11-16（晚）
前作：[`2026-11-16-speed-and-exceeding.md`](./2026-11-16-speed-and-exceeding.md)
本次改动：`tools/train_gen.py` 新增 `--mem-pool`（含 `pool_memory` / `encode`）、
`tools/eval_all.py` 按 checkpoint 记录的 `mem_pool` 复现同样的池化、
`tests/test_gen_contract.py` 新增 1 条可手算的测试。

---

## 0. 睡前结论

1. **错误解剖（600 行，新判据）**：结构几乎不会错，**根算子错只有 1.0%**；
   最大的一类是 **"结构对、部件错" 19.3%**，其次 "根对、树不同" 9.7%。
   `vs_char` 的瓶颈是**部件判别**，不是结构、不是搜索、不是字母表。
2. **`--enc-pos` 是一个明码标价的交易**（同分辨率干净对照 `s2k_best` vs `pos1_best`）：
   交换半幅的 `keeps` **0.758 → 0.000**（真的开始读排布），代价是 Ext J **−1.7 点**
   （0.7083 → 0.6917）。Ext J 看不见收益，因为 Ext J 的排布是"常用排布"，
   可以靠**部件身份**反推（氵 必须在左）。
3. **字母表不是瓶颈**（这条能省掉一整晚）：按"部件是否在当前 123 字表内"分层，
   `some in alphabet` 0.6935 vs `none in alphabet` 0.6967 —— **无差别**。
   好处只有"答案更短"，不是"更准"。
4. **换字符级语言能把 13.74 节点压到 3.15**（99.9% 的行可用 2,686 个部件字写出），
   但**会把 `vs_ids` 上限从 1.0000 降到 0.7551**。要赢的那个数字是 `vs_ids`，
   所以**今晚不要换语言**。
5. **没有免费选取器**：beam 4 里平均 **3.80 个不同写法**（不是近似重复），
   而 `cluster` 投票、最长/最短、合法性筛选全部不优于 rank-1（0.6983）。
   候选池 0.7800 与 top-1 之间那 5.5 点，只能靠改模型拿。
6. **今晚唯一有正向外部证据的杠杆是合成/裁剪增广**（han2ids v0.5 的全部 +3.7 点，
   CI 3.09–4.33）。我们的 `--crop-aug` 此前**从没跑完过一个 epoch**
   （训练报告 §9.6：`crop1` 在 epoch 1 被中止，没有 checkpoint）；
   **本次已 smoke 通过**：128 px、160 行、1 epoch，扩增出 +69 条部件行
   （占训练集 44.52%），loss 4.78 收敛正常、无异常。**所以今晚它可以直接上。**

---

## 1. 基准数字（同一批 600 行、同一把尺子）

| checkpoint | `enc_pos` | px | `vs_char` | `vs_ids` | orig | swap | keeps |
| --- | --- | --: | --: | --: | --: | --: | --: |
| `s2k_best` | False | 128 | **0.7083** | 0.6567 | 0.7583 | 0.0000 | **0.7583** |
| `pos1_best` | **True** | 128 | 0.6917 | 0.6433 | 0.7083 | 0.0667 | **0.0000** |
| `res192_best` | False | 192 | 0.6983 | 0.6550 | 0.7583 | 0.0000 | 0.7667 |

`orig/swap/keeps` 是 120 对交换半幅（`tools/structure_readout` 的口径）。
**这是第一次在完全相同的行、完全相同的判据下比较 `enc_pos` 开关**；
训练报告 §4.6 的"位置修好了但没涨点"是在旧的 BFS 判据下得的。

---

## 2. 错误解剖（`res192_best`，beam 4，600 行）

| 类 | 占比 |
| --- | --: |
| 完全一致 | 33.0% |
| 等价写法 | 32.5% |
| **结构对、部件错** | **19.3%** |
| 根对、树不同 | 9.7% |
| 字对、粒度不同 | 4.5% |
| 根算子错 | **1.0%** |

失败行的**叶子 F1 = 0.842**：错的时候通常只错一两个部件，不是整字读错。

按根算子：`⿰` 0.712（n=378）、`⿱` 0.750（n=168）、其他 0.444（n=54）。
按 gold 深度：2 层 0.674、3 层 0.752、4 层 0.725、5 层 0.611 —— 没有单调崩塌。

**含义**：想涨 `vs_char` 只能提升"部件认得多准"。这与"位置""结构文法""beam 宽度"
都无关，后三者已经被本轮测量排除。

---

## 3. 三个被排除的方向（省下来的时间就是收益）

| 方向 | 测量 | 结论 |
| --- | --- | --- |
| 扩大部件字母表 123 → 数千 | 分层：在表内 0.6935 vs 不在表内 0.6967 | **不影响准确率**，只缩短输出 |
| 换字符级目标语言 | 节点 13.74 → 3.15（99.9% 可行） | `vs_ids` 上限 1.0000 → 0.7551，**不要换** |
| beam 内免费选取 | `cluster` 0.6950、`longest` 0.2717、`shortest` 0.3983 | 全部 ≤ rank-1 的 0.6983 |

（beam 里 3.80/4 个写法互不相同，说明候选不是近似重复；`_pick_diverse` 在多假设训练里
仍有意义，只是不能用来当选器。）

---

## 4. 今晚的建议：两个臂，一个判据

### 4.1 臂 A（主推）：`--crop-aug` 首次跑完，配 `--mem-pool 2`

```powershell
# 臂 A：裁剪/合成增广（我们已有实现，从未跑完过）
.venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_codecharts --image-size 192 --patch-size 4 `
    --enc-stages 1 --enc-width 256 --enc-depths 6 --enc-window 8 `
    --mem-pool 2 --amp bf16 --batch-size 24 --accum 2 --epochs 6 --lr 1e-4 `
    --crop-aug 0.5 --init-from temp/gen/res192_best.pt `
    --save-dir temp/gen --run-name crop2 --eval-samples 60 --eval-beam 2

# 臂 B：除 --crop-aug 外完全相同（归因前提，训练报告 §9.6 已写明）
.venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_codecharts --image-size 192 --patch-size 4 `
    --enc-stages 1 --enc-width 256 --enc-depths 6 --enc-window 8 `
    --mem-pool 2 --amp bf16 --batch-size 24 --accum 2 --epochs 6 --lr 1e-4 `
    --init-from temp/gen/res192_best.pt `
    --save-dir temp/gen --run-name ctrl3 --eval-samples 60 --eval-beam 2
```

`--mem-pool 2` 现在会把池化写进 checkpoint 的 `args`，`eval_all` 会把同一份池化
复现出来（§5），所以「训练的模型」和「评测的模型」不可能悄悄不一致。
它同时把解码步从 23.65 ms 降到 6.60 ms，**让 6 个 epoch 的评测时间也降下来**。

### 4.2 判据（三看，缺一不可）

```powershell
# (1) 规范形精度：必须 crop2 > ctrl3（不是 > res192）
.venv\Scripts\python.exe -m tools.eval_all --models crop2_best,ctrl3_best,res192_best `
    --eval-slice 200 --batch-size 8
# (2) 排布能力：keeps 要下降
.venv\Scripts\python.exe -m tools.structure_readout --ckpt temp/gen/crop2_best.pt --n 120
# (3) 速度
.venv\Scripts\python.exe -m tools.bench_inference --systems ours --ours temp/gen/crop2_best.pt `
    --n 8 --repeat 7 --beams 4
```

**判据的红线**：`crop2_best` 只有高于 **`ctrl3_best`** 才算增广有效；
只高于 `res192_best` 就等于"多训了几个 epoch"（这是 11-13 日报告里 `style1` 的教训）。

### 4.3 如果只跑一个臂

跑臂 A（`crop2`），但睡前先确认 `--crop-aug 0.5` 能在 100 步内出非零 loss 且不报错；
**没有对照就无法归因**，那时只能把它当作"候选 checkpoint"而不是"已验证的改进"。

---

## 5. 本次的代码改动

| 文件 | 改动 |
| --- | --- |
| `tools/train_gen.py` | 新增 `--mem-pool`（默认 1=关）；`pool_memory` / `encode` 两个函数；4 处编码器调用全部走 `encode`；`mem_pool` 写进 checkpoint `args`；启动行打印 `memory 48x48 (pooled 24x24 for the decoder)` |
| `tools/eval_all.py` | `_encode(model, xb, mem_pool)`；从 checkpoint 的 `args` 读 `mem_pool`，**评测与训练不可能不一致** |
| `tests/test_gen_contract.py` | `pool_memory` 的一组可手算断言（2×2 块均值、k<2 恒等、非平方 token 数不动） |

smoke 验证：`--mem-pool 2` 训练 → checkpoint `args.mem_pool = 2` → `eval_all` 复现并跑通。

---

## 6. 局限

1. **`enc_pos` 的 −1.7 点是 600 行上的点估计**，1σ≈2 点，统计上不显著；但 `keeps`
   的方向是确定的（0.758→0），所以"位置换来排布能力、代价在 1–2 点量级"是可靠的说法。
2. **臂 A/B 的预期没有直接证据**：+3.7 来自 han2ids 的**渲染期合成**，我们的
   `--crop-aug` 是**裁剪真实图**，机制相近但不是同一件事。
3. **`--crop-aug` 已 smoke 通过但只跑了 160 行 / 1 epoch**：它确实会扩增
   （+69 部件行 = 44.52%），loss 正常，但"在 192 px 全量上、6 个 epoch 不炸"仍未验证；
   显存与时长也未实测。今晚开跑后前 100 步仍需盯一下。
4. 错误解剖只有 600 行、单一 checkpoint（`res192_best`）。
5. §4.1 的两条命令**没有实际运行过**（除 `--mem-pool` 的 smoke）；参数名对照过
   `tools/train_gen.py` 的 `add_argument`，但显存/时长未实测。
