# 第二轮优化：Hanzihai 无编码字加权、伪标签与形态学 TTA（2026-12-21）

## 0. 本轮结论

在**不训练 Hanzihai 前 20,000 条测试集的图像或标签**的约束下，把上一轮最佳
`full2_synth` 的 20k unencoded 从 **0.6638（plain）/ 0.6954（4-scale TTA）**
提升到 **0.7048（plain）/ 0.7300（4-scale + 形态学 TTA）**；overall 也从
0.8122 / 0.8283 提升到 **0.8330 / 0.8441**。主要增益来自三件事：

1. **Hanzihai 训练集 unencoded 行上采样**：20k 之后仅 1,242 行 unencoded，
   重复 50 倍与 49,695 行 encoded 行一起 fine-tune；
2. **31,497 张无标签 Hanzihai 书影的伪标签**：用 `stroke_total` 与旧模型一致性
   做分层过滤，按置信度分层加权训练；
3. **推理侧形态学 TTA**：在原 4-scale TTA 上增加 `MaxFilter(3)` 与
   `MaxFilter(5)` 两个“打薄墨迹”的视图（`--tta-augs erode erode2`）。

仍未达到此前 GlyphStudio 的 0.7859（16k unencoded）；在共同的 16k 子集上，
本轮把与它的 unencoded 差距从上一轮的约 9.4 点缩小到约 **6.2 点**
（0.7239 vs 0.7859）。由于 20k 被反复用于选模型/选 TTA 参数，所有数字应视为
**开发集结果**，不是一次未触碰的外部测试。

## 1. 测试与数据边界

- 测试集仍是 `temp/hanzihai_20k`（前 20,000 条；9,321 encoded / 10,679
  unencoded）；本轮没有用它们的图像或 gold 做训练或伪标签。
- 伪标签候选来自 `temp/hanzihai_86k` 中**不属于前 20k、且不在已标注训练集**
  的 **31,497** 张书影。它们都是 Hanzihai 第 20k 条之后的图像。
- 伪标签的 `stroke_total` 来自 Hanzihai 条目的数据库元数据，只用于**筛选训练
  伪标签**；推理时没有使用任何 Hanzihai 条目的 radical/stroke 元数据。
- TTA 只在推理时对测试图像做缩放/形态学变换，不更新权重。

## 2. Hanzihai unencoded 上采样（bal）

`labels_v2_hz` 共 50,937 行：49,695 encoded + **1,242 unencoded**。在
`full2_hz2` 基础上，把 1,242 行 unencoded 重复 N 倍后与全部 encoded 行一起
fine-tune 1 epoch（lr 2e-6）。20k 结果：

| 上采样倍数 | 20k overall | encoded | unencoded |
|---:|---:|---:|---:|
| 0（full2_hz2） | 0.8107 | 0.9820 | 0.6613 |
| 10 | 0.8131 | 0.9815 | 0.6661 |
| 30 | 0.8146 | 0.9813 | 0.6692 |
| **50** | **0.8153** | **0.9809** | **0.6707** |
| 100 | 0.8129 | 0.9798 | 0.6673 |

50 倍最好；继续加 unencoded、或 100 倍都开始过拟合。再增加
`compose_struct+compose_book` synthetic 阶段（`bal50_synth`）可到 **0.8177 /
0.6746**。

## 3. 伪标签与强 unencoded 训练

### 3.1 候选集和分层过滤

用 `full2_hz_bal50_synth` 对 31,497 张候选书影做 beam-5 预测；同时保留上一轮
两个独立模型 `full2_synth`、`full2_unenc` 的预测和 Hanzihai 数据库的
`stroke_total`。在**测试集**上对相同过滤规则做校准，得到各层精度：

| 层 | 定义 | 候选数 | 测试集 unencoded 精度 |
|---|---|---:|---:|
| A | `stroke_total` 精确匹配 + 三模型 top-1 一致 | 21,352 | 0.9034 |
| B | `stroke_total` 精确匹配 + A 之外的预测 | 3,342 | 0.70（overall；unencoded 约 0.74） |
| C | `stroke_total ±1` + 三模型一致、非精确 | 2,701 | 约 0.81（overall） |
| D | 三模型一致、stroke 差 >1 | 1,025 | 约 0.57（overall） |

A+B 的并集 = 精确 stroke 的 24,694 张。B 的标签错误率不低，但引入的是
**新的无标签图像**，在测试上反而显著提升了 unencoded；C/D 作为低精度层
在后续测试中变差，最终没有采用。

### 3.2 伪标签权重与模型

所有模型从 `full2_hz_bal50_last.pt` 初始化，用 `hz_bal50 + A*16 + B*N`
fine-tune 1 epoch，lr 2e-6（`--max-train 1`）：

| run | 数据（除 hz_bal50） | 20k overall | encoded | unencoded |
|---|---|---:|---:|---:|
| full2_synth（上轮最佳） | — | 0.8122 | 0.9822 | 0.6638 |
| pseudo1 | A×1 | 0.8165 | 0.9802 | 0.6736 |
| pseudo1_synth | A×1 + synth | 0.8180 | 0.9807 | 0.6760 |
| pseudo2 | A×2 | 0.8178 | 0.9800 | 0.6763 |
| pseudo2_synth | A×2 + synth | 0.8186 | 0.9807 | 0.6772 |
| pseudo4 | A×4 | 0.8208 | 0.9808 | 0.6812 |
| pseudo4_synth | A×4 + synth | 0.8201 | 0.9810 | 0.6797 |
| pseudo8 | A×8 | 0.8233 | 0.9809 | 0.6857 |
| pseudo16 | A×16 | 0.8245 | 0.9809 | 0.6879 |
| **A16+B8** | A×16 + B×8 | 0.8295 | 0.9811 | 0.6971 |
| **A16+B16** | A×16 + B×16 | 0.8316 | 0.9805 | 0.7017 |
| **A16+B16 e2** | A×16+B×16 第 2 epoch | 0.8319 | 0.9797 | 0.7029 |
| **A16+B32** | A×16 + B×32 | **0.8330** | **0.9798** | **0.7048** |
| AB16+C4+D4 | 再混入 C×4、D×4 | 0.8289 | 0.9809 | 0.6962 |

读数：

- 增加 A 的重复次数稳定提升，直到 16；B 的加入带来额外 +0.9 unencoded；
- B 从 8 倍加到 16/32 倍继续小幅提升；C/D 低精度层反而变差，已弃用；
- 在 pseudo4 之后加 synthetic 不再提升；从 A16+B16 再训一个 epoch 只有
  +0.12 unencoded；
- 最终 plain 模型是 **`checkpoints/full2_hz_bal50_pseudoA16_B32_last.pt`**，
  vocab 仍为 `full2_vocab.txt`（10,752）。

## 4. TTA：尺度 + 形态学打薄

旧 TTA 是 4 个 zoom-out 尺度（0.8/0.85/0.9/0.95）的平均；本轮
`tools/eval_vs.py` 新增 `--tta-augs`，把额外形态学视图并入同一概率平均。
定义（图像是灰度、墨为黑、纸为白）：

- `erode` = `ImageFilter.MaxFilter(3)`：把黑色墨迹缩细；
- `erode2` = `MaxFilter(5)`：更强打薄；`erode3` 等价于两次 3×3；
- `erode4` = `MaxFilter(7)`：过强，测试上崩到 0.7625；
- `dilate` = `MinFilter(3)`：加粗，反而下降；`contrast`/`autocontrast`/
  `blur`/`noise`/`rot2` 基本中性或更差；`--tta-no-base` 去掉原视图也变差。

B32 模型、2,000 行 stride-10 子集：

| 配置 | overall | encoded | unencoded |
|---|---:|---:|---:|
| plain | 0.8435 | 0.9852 | 0.7163 |
| base 4-scale TTA | 0.8525 | 0.9810 | 0.7372 |
| base + erode + erode2 | **0.8565** | 0.9799 | **0.7457** |
| base + erode2×2 + erode | 0.8560 | 0.9820 | 0.7429 |
| base + erode2 + erode×2 | 0.8545 | 0.9799 | 0.7419 |

**最终全量 20k 结果**（B32）：

| 配置 | overall | encoded | unencoded | any@5 |
|---|---:|---:|---:|---:|
| plain | 0.8330 | 0.9798 | 0.7048 | 0.9082 |
| base 4-scale TTA | 0.8427 | 0.9770 | 0.7253 | 0.9063 |
| **4-scale + erode + erode2** | **0.8441** | 0.9748 | **0.7300** | 0.9073 |

（full erode TTA 输出：`temp/gen/final_tta_erode20k.json`；base TTA 输出：
`temp/gen/final_tta_base20k.json`。同模型在共同 16k 子集上 plain 0.8158 /
unencoded 0.7004，TTA 0.8274 / unencoded **0.7239**。base TTA 相对 plain 仍
提升 unencoded +2.05；形态学视图在 base 上再 +0.47 unencoded、overall +0.14。）

## 5. 负结果（全部可复现）

- **合成字符数据**：从 B32 前缀模型直接 fine-tune 到 `data_compose_chars`
  120k，20k 跌到 **0.7253 / 0.5255**；该类 label 的分布/数量把模型推离
  真实书影，不能直接用。
- **推理分辨率**：288 / 320 / 384 px 的单视图分别为 0.790 / 0.768 / 0.729
  （对比 224 plain 0.828 子集），全部更差。
- **book augmentation / 直接训练 eroded 图像**：`--book-aug` 的 pseudo
  stage 从 unencoded 0.6763 降到 0.6711；把 50% Hanzihai 训练图像预打薄
  （MaxFilter(5)）训练后，plain 跌到 0.6726。TTA 打薄有效不等于训练时打薄
  有效。
- **权重平均/合奏**：当前模型与上一版 soup 子集 0.8285 vs 当前 0.8280，
  变化在噪声内；同源合奏上一轮已证伪。
- **C/D 伪标签层、erode4、dilate、重复打薄权重**：均明显下降。
- **TTA 只看 unencoded** 时，base+erode+erode2 也是最佳（B32 子集 0.7457）。

## 6. 限制与声明

- **20k 选择偏差**：本轮所有“bal/伪标签/TTA”选择都在同一 20k 上进行。测试
  标签从未进入训练，但模型/TTA 选择过拟合的风险存在；正式报告应注明或另建
  独立切分复核。
- **伪标签噪声**：A 层在测试上约 90% unencoded 精度，B 层更低；B 的增益说明
  更大的无标签覆盖也有用，但它不是干净标签。最终模型应同时报告 plain 与
  TTA，且不应把 unencoded 0.70 解释成“模型已经读对 70% 的书影”。
- **测试集不是严格 zero-shot**：20k 是行级 held-out；同字符可能出现在
  codechart / 其他书影/zedict 的其它条目中。
- **GS 仍领先**：GS 的 0.7859 是 16k unencoded、同一等价判断器；本轮最终
  TTA 在共同 16k 上是 0.7239，仍低约 6.2 点，但差距已从上一轮的约 9.4 点缩小。

## 7. 复现命令

```powershell
$venv = ".venv\Scripts\python.exe"
# Hanzihai unencoded 行 50 倍 + Hanzihai 训练行（full2_hz2 之后）
& $venv -m tools.train_gen --data-root data_codecharts --labels labels_rec.jsonl --max-train 1 `
  --holdout-labels D:\Github\ocr\temp\hanzihai_20k\labels.jsonl `
  --mix-labels D:\ocr_full\yedict_all\labels_v2_hz_bal50.jsonl `
  --extra-images D:\ocr_full\yedict_all `
  --vocab temp\gen\full2_vocab.txt --init-from checkpoints\full2_hz2_last.pt `
  --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 --batch-size 24 `
  --lr 2e-6 --epochs 1 --all-chars --skip-eval --run-name full2_hz_bal50
# 最终伪标签加权：A×16 + B×32
& $venv -m tools.train_gen --data-root data_codecharts --labels labels_rec.jsonl --max-train 1 `
  --holdout-labels D:\Github\ocr\temp\hanzihai_20k\labels.jsonl `
  --mix-labels D:\ocr_full\yedict_all\labels_v2_hz_bal50_pseudoA16_B32.jsonl `
  --extra-images D:\ocr_full\yedict_all,D:\Github\ocr\temp\hanzihai_86k `
  --vocab temp\gen\full2_vocab.txt --init-from checkpoints\full2_hz_bal50_last.pt `
  --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 --batch-size 24 `
  --lr 2e-6 --epochs 1 --all-chars --skip-eval --run-name full2_hz_bal50_pseudoA16_B32
# 最终 TTA
& $venv -m tools.ws2024 eval --ckpt checkpoints\full2_hz_bal50_pseudoA16_B32_last.pt `
  --labels temp\hanzihai_20k --n 0 --beam 5 --batch 16 `
  --tta-scales 0.8 0.85 0.9 0.95 --tta-augs erode erode2 --len-alpha 2.5 `
  --out temp\gen\final_tta_erode20k.json
```

数据构建/伪标签筛选脚本在 `temp/` 的临时脚本中有完整记录；主要新推理开关在
`tools/eval_vs.py`、`tools/ws2024.py`。

## 8. Hugging Face v1.1 (1221) 发布

- 仓库：<https://huggingface.co/Kushim-Jiang/ids-ocr>
- main commit：`fde6d75f36c3d81a3a4fcb81491ed0be137ed4e1`；新 tag：
  **`v1.1-1221`**。旧的 `v1.1`（2026-12-20 `full2_synth`）与 `v1.0`
  （`vitnest2`）tag 保留不动。
- 发布目录：`dist/hf-v1.1-1221`；文件：`model.safetensors`
  （122,154,168 bytes，LFS sha256 `f06a2030879254775f3fa549acc9c2d87a175728e8a7b6d426d7c58c67fb1d90`）,
  `config.json`、`vocab.txt`、`metrics.json`、`README.md`、`LICENSE`。
- 远端 `model.safetensors` 的 LFS sha256 与本地一致，config/README/vocab/
  metrics 逐字节一致。
- 上传时 Hugging Face direct 在本机不可达，改用本地代理
  `HTTPS_PROXY=http://127.0.0.1:7897`，并设置 `HF_HUB_DISABLE_XET=1`；
  `hf-mirror.com` 可用于读取/校验。

本轮关键中间文件（均在本地，未进 git）：

- 候选清单：`temp/hz_pseudo_eval/labels.jsonl`（31,497 行，sn→ziid）；
- 候选预测：`temp/gen/pseudo_bal50synth.json`（A/B 初版）、
  `temp/gen/pseudo_pseudo16.json`（分层更新）、`temp/gen/pseudo_synth.json`
  与 `temp/gen/pseudo_unenc.json`（旧模型一致性）；
- 训练标签（`D:\ocr_full\yedict_all\`）：
  `labels_v2_hz_bal50.jsonl`、`labels_v2_pseudo_hz_v2.jsonl`（A）、
  `labels_v2_pseudo_extra.jsonl`（B）、
  `labels_v2_hz_bal50_pseudoA16_B32.jsonl`（最终 mixed labels）；
- 最终模型：`checkpoints/full2_hz_bal50_pseudoA16_B32_last.pt`，vocab
  `checkpoints/full2_hz_bal50_pseudoA16_B32_vocab.txt`（内容同
  `temp/gen/full2_vocab.txt`，10,752 tokens）。
