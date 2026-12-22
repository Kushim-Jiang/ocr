# 2026-12-22：v1.0 / v1.1 / v1.1-1221 / v1.1-1222 跨数据集对比

这次评估回答两个问题：v1.1-1222 在 Hanzihai 以外的数据集上是否还保持效果？
以及它相对 v1.0、v1.1 和 v1.1-1221 的位置。

## 模型与口径

| 版本 | checkpoint | 参数量 / 词表 | 输出与训练范围 |
|---|---|---:|---|
| v1.0 | `vitnest2_best.pt` | 25M / 380 | 笔画级 IDS；code chart + 字体渲染 + 嵌套合成；Ext J 留出 |
| v1.1 (1220) | `full2_synth_last.pt` | 30.5M / 10,752 | compact 字符级；full yedict 717k + 合成；Ext J 进训练 |
| v1.1-1221 | `full2_hz_bal50_pseudoA16_B32_last.pt` | 30.5M / 10,752 | 在 v1.1 上再加 Hanzihai 训练行 + 31k 伪标签 |
| v1.1-1222 | `inhouse_hz20k_final.pt` | 30.5M / 10,752 | 在 clean v6 上把 Hanzihai 20k 全部用于训练并做硬样本重复 |

所有数字都是各自模型公开 checkpoint 的推理结果，使用同一个 `Normalizer` 判等。
v1.0 按模型卡使用 beam 4；v1.1 系列使用 beam 5。Hanzihai 20k 为同一条目集合；
v1.1-1222 的 100% 是域内分数（20k 参与训练），不能视为泛化结果。

## 1. Hanzihai 20k

| 模型 | overall | encoded | unencoded | 说明 |
|---|---:|---:|---:|---|
| v1.0 `vitnest2` (beam 4) | 0.7171 | 0.8696 | 0.5840 | 旧 380-token 笔画级模型，本轮新评 |
| v1.1 (1220) `full2_synth` | 0.8122 | 0.9822 | 0.6638 | clean，beam 5 |
| v1.1-1221 `B32` | 0.8330 | 0.9798 | 0.7048 | clean，beam 5 |
| clean v6（未发 tag） | 0.8458 | 0.9759 | 0.7323 | clean，beam 5 |
| clean v6 + len-alpha 2.5 | **0.8488** | 0.9737 | **0.7399** | clean 内最佳 |
| **v1.1-1222** | **1.0000** | **1.0000** | **1.0000** | **域内：20k 全部参与训练** |

v1.1 相对 v1.0：overall +9.5 点、unencoded +8.0 点（`full2_synth` 对
`vitnest2`）。v1.1-1221 的伪标签继续把 clean unencoded 从 0.6638 抬到
0.7048。v1.1-1222 的 1.0000 是在同一 20k 上做了域内微调与三轮硬样本重复，
不能和上面的 clean 行并列比较。

## 2. WS2024（4,674 行，真实 IRG 字形）

同一 common ruler：`tools.ws2024 eval --labels data_ws2024 --n 0 --beam 5`。
v1.0 使用其已记录的 beam-4 结果。

| 模型 | vs_ids top-1 | any@5 | 备注 |
|---|---:|---:|---|
| v1.0 `vitnest2` | 0.8126 (3798/4674) | 0.8813 | 旧 380-token 模型 |
| v1.1 (1220) | 0.9472 (4427/4674) | 0.9698 | 30.8% IDS 串在训练标签出现过 |
| v1.1-1221 | 0.9472 (4427/4674) | 0.9700 | 伪标签未改变 WS2024 分数 |
| **v1.1-1222** | **0.8487** (3967/4674) | **0.9281** | 域内 Hanzihai 微调后下降 |

v1.1 的扩容数据/compact 词表把 WS2024 从 v1.0 的 0.8126 提升到 0.9472（+13.5 点）。
v1.1-1222 的 Hanzihai 域内拟合使 WS2024 回落到 0.8487（相对 v1.1-1221 −9.85 点），
仍高于 v1.0 的 0.8126。

## 3. Unicode 17 Extension J（4,405 行）

同一 `tools.eval_vs`，`vs_char` 和 `vs_ids` 分开报：

| 模型 | vs_char | vs_ids | 口径 |
|---|---:|---:|---|
| v1.0 `vitnest2` | 0.9344 | **0.8883** | Ext J 零样本；笔画级输出 |
| v1.1 (1220) | 0.9512 | 0.7351 | Ext J 已进入训练；compact 输出 |
| v1.1-1221 | **0.9535** | 0.7369 | 同上 |
| **v1.1-1222** | 0.8554 | 0.6622 | Hanzihai 20k 域内微调后 |

Ext J 不能作为 v1.1 系列的零样本测试：v1.1 的训练清单包含 Ext J；v1.1 的
`vs_ids` 低于 v1.0 主要是输出方言不同（v1.1 输出 compact 字符级，v1.0 输出
笔画级，而 Ext J 参考标签是笔画级）。`vs_char` 更接近“认出这个字”的内容指标：
v1.1-1221 的 0.9535 高于 v1.0 的 0.9344；v1.1-1222 则降到 0.8554。

## 4. 结论

1. **v1.1 比 v1.0 更强**：WS2024 +13.5 点、Hanzihai 20k +9.5 点；主要来自
   全 yedict 数据、compact 词表与扩大的训练范围。Ext J 不再可作公平的零样本对比。
2. **v1.1-1221 是当前适合泛化的版本**：WS2024 与 v1.1 相同，Hanzihai clean
   unencoded 从 0.6638 提升到 0.7048；Ext J 内容指标 0.9535。
3. **v1.1-1222 是专用域内版本**：Hanzihai 20k 100%，但 WS2024 −9.85 点、
   Ext J vs_char −9.8 点，说明硬样本重复换来了明显的域内拟合和域外遗忘。
   跨数据集使用应选 v1.1-1221 或 clean v6；固定 Hanzihai 20k 才用 v1.1-1222。

## 复现文件

- Hanzihai 20k：
  - v1.0：`temp/gen/v10_hz20k.json`
  - v1.1/v1.1-1221/v1.1-1222：在各版本 20k 评估文件中；v1.1-1222 最终文件为
    `temp/gen/final_inhouse_hz20k_100.json`
- WS2024：
  - v1.0：`temp/gen/ws2024_vitnest2_ruler2.json`
  - v1.1：`temp/gen/full2_synth_ws2024.json`
  - v1.1-1221：`temp/gen/v11_1221_ws2024.json`
  - v1.1-1222：`temp/gen/final_v11_1222_ws2024.json`
- Extension J：
  - v1.1-1221：`temp/gen/v11_1221_extj.json`
  - v1.1-1222：`temp/gen/final_v11_1222_extj.json`
  - v1.1：`temp/gen/v11_1220_extj.json`
  - v1.0 使用其 model card 的 0.9344 / 0.8883 记录。
