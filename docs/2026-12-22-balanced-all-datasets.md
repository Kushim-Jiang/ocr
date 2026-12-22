# 2026-12-22：从昨天 v6 出发，多数据集均衡训练

用户澄清：并不要求 Hanzihai 20k 100%，而是希望模型在所有可用训练集上都尽可能高。
因此撤掉今天的 in-domain 100% checkpoint，从 **昨天的 clean v6** 出发，做两组
均衡训练，并取与 v6 的权重 soup。

> v6 = `checkpoints/full2_hz_bal50_pseudoA16_B32_v6_last.pt`（12-21 的 clean
> pseudo 模型，Hanzihai 20k overall 0.8458 / unencoded 0.7323，WS2024 0.9482，
> Ext J 0.9544/0.7371）。

## 1. 两组均衡训练

### A：full yedict + Hanzihai 20k + 伪标签

`labels_v2_balanced_all.jsonl`（823,553 行）：

- `labels_v2.jsonl` 全部 716,744 行（含 Hanzihai train、20k、Ext J）；
- Hanzihai 20k 额外 ×4（合计约 ×5）；
- v6 伪标签 A/B 各 1 份。

从 v6 起，带增强、dropout 0.1、weight decay 1e-4、lr 2e-6、1 epoch。
结果：Hanzihai 0.8448 / unencoded 0.7237，WS2024 0.9365，Ext J 0.9421/0.7289。
**没有超过 v6**，说明把 full yedict 重新混合会冲掉一部分 Hanzihai 特化。

### B：全部有标签集合

`labels_v2_all_datasets.jsonl`（1,546,490 行）：

- `labels_v2.jsonl` 全部 716,744 行；
- Hanzihai 20k 额外 ×19（合计约 ×20）；
- v6 伪标签 A×8、B×16；
- WS2024 4,674 行×10；
- Novel-IDS 13,483 行×10。

从 v6 起，同样 1 epoch / lr 2e-6。结果：Hanzihai **0.8694 / 0.7691**，
WS2024 0.8605，Ext J 0.8742/0.6772。Hanzihai 提高，但 WS2024/Ext J 明显下降，
单用 B 并不均衡。

## 2. 权重 soup：0.5 × v6 + 0.5 × B

把两份同架构 checkpoint 的参数各取 0.5（`soup_v6_B05_last.pt`）；单模型推理，
不需要 ensemble 两份权重。

| 模型 | HZ20k overall | HZ unenc | HZ any@5 | WS2024 | ExtJ vs_char | ExtJ vs_ids |
|---|---:|---:|---:|---:|---:|---:|
| v1.1-1221 clean | 0.8330 | 0.7048 | 0.9082 | 0.9472 | 0.9535 | 0.7369 |
| v6 clean | 0.8458 | 0.7323 | 0.9157 | 0.9482 | 0.9544 | 0.7371 |
| A (full yedict + HZ) | 0.8448 | 0.7237 | 0.9215 | 0.9365 | 0.9421 | 0.7289 |
| B (all datasets) | 0.8694 | 0.7691 | 0.9375 | 0.8605 | 0.8742 | 0.6772 |
| old 1222 (100% in-domain, withdrawn) | 1.0000 | 1.0000 | 1.0000 | 0.8487 | 0.8554 | 0.6622 |
| **0.5×v6 + 0.5×B** | **0.8590** | **0.7520** | **0.9283** | **0.9491** | **0.9512** | **0.7355** |

Soup 相对 v6：Hanzihai overall +1.32、unencoded +1.97；WS2024 +0.09；Ext J
vs_char −0.32、vs_ids −0.16。相对 v1.1-1221：Hanzihai +2.60/+4.72，
WS2024 +0.19，Ext J vs_char −0.23、vs_ids −0.14。它比 v6 更偏 Hanzihai，
同时几乎保住 WS2024/Ext J，是目前最均衡的单个模型。

注意：B 的训练清单含 WS2024 与 Novel-IDS，因此 soup 的 WS2024/Ext J 指标
也带有域内成分；它不是 clean 评测。v1.1-1221 仍是 clean 发布版。Hanzihai 20k
在 B 中训练过，所以 soup 的 Hanzihai 0.8590 也是域内指标，只是没有走 100%
硬拟合路线。

## 3. 文件

- soup checkpoint：`checkpoints/balanced_v1.1-1222.pt`
  （由 `checkpoints/soup_v6_B05_last.pt` 复制；约 116.5 MB，去掉了 optimizer state）；
- 词表：`checkpoints/balanced_v1.1-1222_vocab.txt`
  （同 `temp/gen/full2_vocab.txt`，10,752 tokens）；
- 评估：
  - Hanzihai：`temp/gen/soup_v6_B05_hz20k.json`
  - WS2024：`temp/gen/soup_v6_B05_ws2024.json`
  - Ext J：`temp/gen/soup_v6_B05_extj.json`
- 两个 soup 源：`checkpoints/full2_hz_bal50_pseudoA16_B32_v6_last.pt`、
  `checkpoints/all_datasets_bal_last.pt`；
- B 的训练日志：`temp/all_datasets_bal.log`；
- 本地 HF 包：`dist/hf-v1.1-1222`（已按 soup 重新构建；见下）。

## 4. 发布状态（后续更新）

最终用户要求“保留 1221、把 1222 换成一个优于 1221 的模型”。综合比较后，
`v1.1-1222` 最终改为 **clean v6**（`checkpoints/full2_hz_bal50_pseudoA16_B32_v6_last.pt`），
HF main commit `01de443d515328db4a4baa807f81cdd143c87980`、tag `v1.1-1222`；
balanced soup 只保留在本地备份（`dist/hf-v1.1-1222-balanced`、
`checkpoints/balanced_v1.1-1222.pt`），不再作为 1222 发布。clean v6 相对 1221
主指标 top-1 全部更高：Hanzihai 0.8458/0.7323 vs 0.8330/0.7048，WS2024 0.9482
vs 0.9472，Ext J 0.9544/0.7371 vs 0.9535/0.7369；次指标 Hanzihai encoded 与
WS2024 any@5 略低（0.9759 vs 0.9798；0.9694 vs 0.9700）。`v1.1-1221` 保留。

以下为 balanced soup 当时的发布记录：

## 4.1 Balanced soup 发布记录

- `dist/hf-v1.1-1222` 已换成 balanced soup 的模型、config、metrics 和模型卡。
- HF 上传已完成：main commit `7215f634809fc4ed12d158548696ffe7dec0b7ec`，
  tag `v1.1-1222` 已改指这个 balanced commit；旧的 100% in-domain commit
  `980ccdd5` 不再是 `v1.1-1222`。模型 LFS sha256：
  `27ba052feda9c5f710f3f70b397506b1789732901aa53831d1b132dcbf206c1b`。
- `v1.1-1221` 仍指向 clean 版（`fde6d75`）。balanced soup 相对 1221：
  Hanzihai overall +2.60、unencoded +4.72，WS2024 +0.19，Ext J vs_char −0.23 /
  vs_ids −0.14；整体不差，因此没有满足“1222 不如 1221 就删除 1221”的条件。
- 若用户希望无论指标如何只保留一个版本，需要另行确认删除目标。
