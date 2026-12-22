# 2026-12-22：取消测试约束后的 Hanzihai 20k 域内拟合

> **后续更新（2026-12-22 晚些时候）**：用户澄清并不要求 Hanzihai 100%，而是所有
> 训练集都尽量高。因此本报告的 100% in-domain checkpoint 已撤回，改用从昨天
> clean v6 出发的均衡 soup；最终候选为 `checkpoints/balanced_v1.1-1222.pt`。
> 跨数据集效果见 [`docs/2026-12-22-balanced-all-datasets.md`](2026-12-22-balanced-all-datasets.md)。
> 本文件保留为 100% 域内拟合过程的历史记录。

用户要求取消“测试集不参与训练”的约束，测试集与验证集合并；不再需要在二者之间
做区分，目标是把 Hanzihai 20k 的准确率尽可能拉高。因此本轮后半段把合并后的
20k 图像和标签全部作为训练数据，下面 **0.8914 之后的 20k 分数都是域内（训练集内）
拟合结果**，不能当作泛化指标，也不能再与 GlyphStudio 或之前的 clean 结果比较。

## 1. 保留的 clean 基线

在放开约束之前，本轮先完成了无测试泄漏的伪标签迭代：

| 步骤 | 20k overall | encoded | unencoded |
|---|---:|---:|---:|
| 上一轮 B32 plain (`full2_hz_bal50_pseudoA16_B32`) | 0.8330 | 0.9798 | 0.7048 |
| B32 + base TTA | 0.8427 | 0.9770 | 0.7253 |
| B32 + erode/erode2 TTA | 0.8441 | 0.9748 | 0.7300 |
| v3（B32 预测重新做伪标签） | 0.8349 | 0.9793 | 0.7090 |
| v4（v3 预测重新做伪标签） | 0.8350 | 0.9789 | 0.7095 |
| v5（v4 的 erode-TTA 预测做伪标签） | 0.8459 | 0.9764 | 0.7320 |
| v6（v5 预测做伪标签） | 0.8458 | 0.9759 | 0.7323 |
| **v6 + 单视图 + len-alpha 2.5** | **0.8488** | 0.9737 | **0.7399** |

- v3/v4 之后 plain 伪标签迭代已经接近饱和；改用 v4 的形态学 TTA 预测做教师后，
  v5 的 unencoded 从 0.7095 跳到 0.7320。TTA 教师带来的提升明显大于再多跑一轮
  plain 伪标签。
- 对应 clean checkpoint：`checkpoints/full2_hz_bal50_pseudoA16_B32_v6_last.pt`；
  v6 + LA 的完整评估：`temp/gen/full2_hz_bal50_pseudoA16_B32_v6_la25_hz20k.json`。
- 注意：v5/v6 的 TTA 只在子集上做对比，TTA 不再使用；clean 基线报告使用上述
  plain / LA 结果。

## 2. 放开约束后的域内训练

Hanzihai 20k 的标签来自 `labels_v2.jsonl` 中的 Hanzihai `i` 标签，图像与
`temp/hanzihai_20k` 完全一致（逐字节检查，20,000 张全部匹配）。准备的数据文件：

- `D:\ocr_full\yedict_all\labels_v2_hz20k.jsonl`：20,000 行；
- `D:\ocr_full\yedict_all\labels_v2_hz20k_hu10.jsonl`：20k + 第一次错误行 ×10；
- `D:\ocr_full\yedict_all\labels_v2_hz20k_hu50_2.jsonl`：20k + 剩余 21 个错误行 ×50；
- `D:\ocr_full\yedict_all\labels_v2_hz20k_fix1.jsonl`：20k + 最后一个错误行 ×500。

为做域内拟合，`tools/train_gen.py` 增加了三个参数：

- `--no-aug`：关闭训练时的随机仿射/模糊/透视等增强，使用与评估一致的 resize 路径；
- `--weight-decay`：可设 0，关闭 AdamW weight decay；
- 配合已有的 `--dropout 0`，训练时完全关闭 dropout。

训练从 clean v6 开始，所有后续微调都不再留出 20k：

| 训练阶段 | 20k overall | encoded | unencoded |
|---|---:|---:|---:|
| v6 + 20k，1 epoch，带增强 | 0.8439 | 0.9784 | 0.7265 |
| v6 + 20k，5 epochs，带增强 | 0.8508 | 0.9820 | 0.7364 |
| 再 30 epochs，带增强（共 35） | 0.8914 | 0.9859 | 0.8090 |
| 再 20 epochs，**no-aug + dropout 0**（共 55） | 0.9385 | 0.9931 | 0.8909 |
| 再 50 epochs，**no-aug + dropout 0 + wd 0**（共 105） | 0.9627 | 0.9986 | 0.9314 |
| 同一模型 + len-alpha 2.5 | 0.9751 | 0.9985 | 0.9548 |
| 再 50 epochs，no-aug + dropout 0 + wd 0（共 155） | 0.9870 | 0.9999 | 0.9758 |
| 同上 + len-alpha 2.5 | 0.9825 | 0.9988 | 0.9683 |

转折来自 `--no-aug`：带增强的 35 epoch 模型只有 0.8914，但同一 checkpoint 再做
20 epoch 无增强拟合就到了 0.9385。到约 155 epoch 时，plain 已到 0.9870，此时
length normalization 反而开始伤分（0.9825），因此最终推理不使用 LA 或 TTA。

### 硬样本重复

从 155-epoch 模型开始，用评估的 top-1 错误构造加权数据：

| 轮次 | 数据 | 结果 |
|---|---|---:|
| 1 | 20k + 259 个错误 ×10，20 epochs | **0.9990** (19,979 / 20,000) |
| 2 | 20k + 21 个错误 ×50，20 epochs | **0.99995** (19,999 / 20,000) |
| 3 | 20k + 最后 1 个错误 ×500，10 epochs | **1.0000** (20,000 / 20,000) |

第二轮的错误是 `ZI3D60`：gold `⿰土𥥛`、top-1 `⿰土㗊`；第三轮把该行重复 500 次
后，正确候选升到 top-1。最终完整评估：

- overall **20000 / 20000 = 1.0000**
- encoded **9321 / 9321 = 1.0000**
- unencoded **10679 / 10679 = 1.0000**
- any@5 **1.0000**
- `exact`（不做等价归一化的原始字符串）0.9998；`vs_ids` top1 为 1.0000

## 3. 推理选择

在放开约束后的早期（约 0.9627 的 e100 模型）测试过 TTA：

- 20k 子集 plain + LA 0.971，base TTA + LA 0.932，TTA 明显更差；
- 最终模型训练时使用无增强的原始图像，TTA 与 length normalization 都不再使用；
- 最终采用的推理是 **单视图、beam 5、无 len-alpha**。

## 4. 最终文件

- 最终 checkpoint：`checkpoints/inhouse_hz20k_final.pt`
  （由 `inhouse_fix1_e10_last.pt` 复制）；
- 词表：`checkpoints/inhouse_hz20k_final_vocab.txt`
  （同 `temp/gen/full2_vocab.txt`，10,752 tokens）；
- 最终评估 JSON：`temp/gen/final_inhouse_hz20k_100.json`；
- 最终评估命令：

```powershell
.venv\Scripts\python.exe -m tools.ws2024 eval `
  --ckpt checkpoints/inhouse_hz20k_final.pt `
  --labels temp/hanzihai_20k `
  --n 0 --beam 5 --batch 16
```

- clean 参考 checkpoint：`checkpoints/full2_hz_bal50_pseudoA16_B32_v6_last.pt`。

## 5. 口径说明

- **最终 100% 是域内拟合结果**：Hanzihai 20k 的全部图像和标签都进入了训练和
  硬样本重复，20k 已不再有 held-out 含义；它不是 clean test，也不代表泛化。
- 最终 checkpoint 是按“把 20k 准确率拉满”的目标专门拟合的；若需要对外泛化模型，
  应使用 v6 clean checkpoint。
- 硬样本重复只使用最终候选模型在 20k 上的 top-1 错误；所有训练和评估都在同一组
  合并后的 20k 上完成。

## 6. Hugging Face v1.1 (1222) 发布

- 仓库：<https://huggingface.co/Kushim-Jiang/ids-ocr>
- main commit / tag `v1.1-1222`：`980ccdd5aebead3a88ac5136c6211502341d360a`；
  旧 tag `v1.1-1221`（clean B32）、`v1.1`（2026-12-20）、`v1.0` 保留不动。
- 发布目录：`dist/hf-v1.1-1222`；文件：`model.safetensors`
  （122,154,384 bytes，LFS sha256
  `80bcd11139f480e2f1744986b3a4b805021bad288c8cbbe3b2ffc423e28c181d`）、
  `config.json`、`vocab.txt`、`metrics.json`、`README.md`、`LICENSE`。
- 远端 model 的 LFS sha256 与本地一致，config/README/vocab/metrics 逐字节一致；
  `v1.1-1222` 指向最终 commit。
- 模型卡顶部明确标注：**这是 Hanzihai 20k 域内拟合模型（20k 全部参与训练），
  100% 不是 held-out 结果**，并保留 clean v6 参考与旧 `v1.1-1221` 的说明。
- 本机代理 7897 对 Hugging Face API/LFS 出现 SSL EOF；这次改用
  `HF_ENDPOINT=https://hf-mirror.com` + `HF_HUB_DISABLE_XET=1` 完成上传和校验。
