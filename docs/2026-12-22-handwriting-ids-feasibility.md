# 手写单字 → IDS：可行性验证（2026-12-22）

问题：当前模型在印刷/书影上已经很强，但能不能把 **手写单字 → IDS** 的准确率显著提高？

结论：**能，而且用公开手写单字数据做小规模微调，提升已经非常明显；但还远没有解决
开放词表/未编码手写的全部问题。**

## 1. 数据与预处理

使用公开的 CASIA-HWDB1.1 单字离线手写数据（HuggingFace 数据集
[`UndefinedCpp/casia-char-1`](https://huggingface.co/datasets/UndefinedCpp/casia-char-1)，
原数据库见 [CASIA 手写数据库](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)；
仅学术研究许可）。本轮只取了两个分片：

- 训练：`handwrite-1.1-train_chunk1.parquet`，25,000 行，去掉不属于中文标签的
  行后 **23,627 张**；
- 测试：`handwrite-1.1-test_chunk1.parquet`，8,096 行，去掉无 IDS 的符号/英文
  后 **7,756 张**（3,755 个 GB2312 汉字）。

字符到 IDS 的目标由 `D:\ocr_full\yedict_all\labels_v2.jsonl` 的
`composed (单字) → ids` 建立。CASIA 原始图像是**黑底白字**，直接喂给训练在
白底黑字上的模型基本全错；统一反相成白底黑字后才是下面这些数。

另外，CASIA 单字图像长宽比不固定（如 51×94）；将图像 **按长边补成正方形**再
缩放到 224 比直接拉成正方形更符合训练分布。

## 2. 结果

所有分数都是 `tools/ws2024 eval` 的 `vs_ids`（确定性 IDS 等价归一化后的 top-1；
括号中是 7,756 张全集或指定子集）：

| 设置 | CASIA 测试 vs_ids top-1 | any@5 |
|---|---:|---:|
| balanced soup，未反转 | 0.0001 | 0.0003 |
| balanced soup，反相、直接拉伸 | **0.0365** | 0.0660 |
| balanced soup，反相 + 正方形 padding（2k 子集） | **0.0516** | 0.0975 |
| 从 balanced soup 微调 3 epoch（23.6k，2k 子集） | **0.3543** | 0.5271 |
| 再 10 epoch（共 13 epoch；2k 子集，raw） | **0.4786** | 0.6674 |
| 同上，2k 子集，pad | **0.4910** | 0.6854 |
| 同上，**7,756 全集，pad** | **0.4945** | **0.6974** |

微调训练 loss 从 3 epoch 的约 1.14 降到 13 epoch 的约 0.64；测试从反相后的
**3.65% → 49.45%**。`any@5` 到 **69.74%**，说明 13 epoch 还没拟合完，候选池里
有大量正确答案，继续训练/更多数据仍有空间。

### 一个额外发现：几乎全是“手写域未见字”

在这两个切片上，训练标签的字符集合与测试标签的字符集合交集只有 **15 个**字符
（train 3,318 个汉字 vs test 3,755 个汉字）。也就是说，这组实验主要在测试
“**模型在印刷体上见过该字，但没在 CASIA 手写训练切片里见过它**”时，能否把
手写风格迁移到正确 IDS。这个切片本身不是 CASIA 官方完整协议，正式数字应使用
官方 writer-disjoint 全集；但它已经说明手写风格适应可以泛化到新字。

## 3. 与印刷/通用效果的关系

把 CASIA 训练数据直接 fine-tune 到 balanced soup 之后，印刷/通用集明显遗忘
（同一子集）：

| 模型 | Hanzihai 2k top-1 | WS2024 2k top-1 |
|---|---:|---:|
| balanced soup | 0.866 | 0.944 |
| CASIA-ft13 | 0.740 | 0.803 |

因此**手写微调不能裸替换通用模型**；正确的做法是把手写数据与印刷/书影数据
联合训练，或加 replay、adapter/LoRA、按任务路由。手写适配是可行的，但需要
保留通用能力的训练配方。

## 4. 与研究现状的关系

- 直接研究“手写单字 → 完整 IDS”的公开工作很少。**DTRNet**（ACM MM 2026）
  是手写**文本行**识别，并用 radical branch 预测 **334-token、3,020 字的闭集
  IDS** 做假字检测，不是单字开放词表 IDS 生成；其代码、权重和 Visual-C3
  处理后数据已公开：[DTRNet](https://github.com/BNU-ERC-ITEA/DTRNet)。
- CASIA-HWDB 有大量单字，但只覆盖约 3,755 个 GB2312 常用字；其中没有未编码
  / 生僻字手写。我们的模型本身是 10,752-token 的开放词表 compact IDS，
  因此“手写风格适应”和“未编码手写标注”是两个不同瓶颈。
- 已有数据可用：CASIA-HWDB1.0–1.2（约 390 万单字）、SCUT-HCCLIB（约 50 万）、
  OpenHandWrite（约 5 万）；均可用于风格适应，但许可和标注字段需要逐套核对。

## 5. 建议路线

1. **扩大到 CASIA 全网**：当前只用了一个 23.6k 分片。CASIA-HWDB1.1 单字训练
   可用全量，一轮 1M 级图像在本机 4060 Ti 约几十分钟；先复现 49% 的切片结果，
   再用官方 train/test writer 划分跑全集。
2. **联合训练/replay**：把 CASIA 单字和原 full-yedict/伪标签/Hanzihai 等混合，
   避免上面观测到的通用能力下降；至少保留 30–50% 通用 replay，或加 adapter。
3. **预处理统一**：反相、按长边补正方形、对比度归一化；A/B 当前分别带来
   +1.2～1.6 点，属于零成本增益。
4. **增强**：弹性形变、笔画粗细/倾斜/墨迹/噪声、随机局部擦除；CASIA 数据
   风格仍只是真实手写的一部分。
5. **架构/辅助任务**：在 decoder 上加字符级/部件级辅助头，或参考 DTRNet 的
   radical branch + IDS-guided confidence；但注意 DTRNet 的词表只有 3,020 字。
6. **未编码/生僻手写**：必须自己收集或半自动标注；可先用我们的开放词表
   IDS 模型做初始伪标签，再用少量人工校正和字级一致性筛选。没有这类标注，
   无法声称解决了“手写生僻字 → IDS”。
7. **更公平的评测**：CASIA 上同时报 `vs_ids`、`vs_char`、seen/unseen 字、
   writer-disjoint、以及 `any@5`（本实验 any@5 69.7% 明显高于 top-1 49.4%，
   说明后处理/更多训练还有空间）。

## 6. 本实验文件

- CASIA 训练切片（反相后）：`temp/casia_11_train`，23,627 张；
- CASIA 测试（反相）：`temp/casia_11_test_inv`，7,756 张；
- CASIA 测试（反相 + 正方形 padding）：`temp/casia_11_test_pad`；
- 基线：`temp/gen/casia11_test_inv_balanced.json`；
- 3 epoch 微调：`temp/gen/casia_ft3_subset.json`；
- 13 epoch 微调 checkpoint：`checkpoints/casia_ft13_last.pt`；
- 13 epoch 全集 pad 结果：`temp/gen/casia_ft13_pad_full.json`；
- 日志：`temp/casia_ft3.log`、`temp/casia_ft13.log`。
