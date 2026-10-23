# 项目开发历史

整个探索过程可分为四个阶段，对应三个模型 checkpoint 及之前的准备阶段。

---

## Phase 0 — 基础设施（基线前）

> 时间：2026-06-29 ~ 2026-07-04
> 成果：IDS 解析器、归一化流水线、数据工具
> 模型：无

### 0.1 数据源导入

将 [yi-bai/ids](https://github.com/yi-bai/ids) 作为 Git 子模块添加到 `ids/` 目录。

| 文件              | 内容                     | 规模         |
| ----------------- | ------------------------ | ------------ |
| `ids/ids_lv0.txt` | 原始 IDS 分解            | 102,032 字符 |
| `ids/ids_lv1.txt` | 一级归一化（约简变体）   | 102,032 字符 |
| `ids/ids_lv2.txt` | 二级归一化（进一步归并） | 102,032 字符 |

### 0.2 IDS 解析器 (`idsparser/parser.py`)

递归下降解析器，格式：`CHAR<TAB>PRIMARY_IDS<TAB>ALT_IDS`

AST 节点（`frozen dataclass`）：

| 类型                             | 含义       | 示例          |
| -------------------------------- | ---------- | ------------- |
| `IDSLeaf(char, suffix)`          | CJK 字符   | `丶.`         |
| `IDSPrimitive(params)`           | 原始笔画   | `#(H)`        |
| `IDSComposite(op, children)`     | IDC 运算符 | `⿱⿰⿻`      |
| `IDSRef(ref)`                    | 自引用     | `{一}`        |
| `IDSBracket(content)`            | 括号参数   | `[1:]`        |
| `IDSExpr(node, suffix, context)` | 完整表达式 | `{一}#(T)(t)` |

**修复 — brackets 被误当子节点**：`[1:]` 参数占用子节点槽位，导致 311 个字符解析丢失。新增 `bracket_param` 字段。

### 0.3 归一化流水线

**lv0→lv1**（7 步）：去标记 → 重括号 → 压缩 → UCV 替换 → 后压缩 → 三元→二元 → 后缀合并。

**重括号时机**：从 UCV 后改为 UCV 前，避免压缩影响等价判定。

**后缀顺序**：参考 lv1 用 `H, V, K, Q, T, P, J`（非字母序）。从参考数据学习每棵树顺序，精确匹配率从 85.0% 升至 89.2%。

**lv1→lv2**（5 步）：UCV level 2 → 压缩 → 三元→二元 → 后缀合并 → extra_lv2 覆盖。匹配率 98.38%。

### 0.4 UCV 规则 (`idsparser/ucv.py`)

| 版本 | 策略               | L1 映射 | 匹配率 |
| ---- | ------------------ | ------- | ------ |
| 旧   | 统计推断（假阳性） | 289     | 81.8%  |
| 新   | 零假阳性           | 105     | 89.2%  |

零假阳性：仅当参考从未使用某变体时才建立映射；多组员共存时生成逐字符覆写（4,156 + 9,233 条）。

### 0.5 训练工具

| 工具                        | 用途                |
| --------------------------- | ------------------- |
| `generate_training_data.py` | 从 IDS 生成训练样本 |
| `generate_from_fonts.py`    | 字体 → 图像         |
| `decompose_strokes.py`      | 笔画链分解          |
| `dashboard.py`              | 训练面板            |

---

## Phase 1 — v0：第一个 OCR 模型

> 时间：2026-07-04 ~ 2026-07-05
> 模型：`temp/ids_ocr_baseline_best_0.pt`（667MB）
> 损失：CE + operator 加权
> 数据：字体渲染 ~700 张

### 1.1 架构

- **Encoder**: ViT（patch=8, embed_dim=256, 6 层）
- **Decoder**: Transformer（256-dim, 6 层, 8 头）
- 输入：128×128 灰度图 → IDS token 序列

### 1.2 字体数据

`generate_from_fonts.py` 从 73 种字体渲染 CJK 字符：

- Pillow 渲染 128×128 灰度图
- 每字体 2,000 字符（cmap ∩ DB）
- 按字体子目录存入 `data_fonts/`
- **总计 ~142k 图像**

Variant：`j/` 字体用 `(J)`，`t/` 字体用 `(T)`，其余默认。

### 1.3 训练

```powershell
python train.py --data-root data_fonts --epochs 100 --batch-size 64 --lr 3e-4
```

Loss: `TreeWeightedLoss` — CE + operator token 2x 权重。小规模可行，泛化差。

---

## Phase 2 — v1：架构重构与笔画链分解

> 时间：2026-07-05 ~ 2026-07-06
> 模型：`temp/ids_ocr_baseline_best_1.pt`（667MB）
> 损失：同上（CE + 加权）
> 改进：Swin Encoder、笔画链分解、vocab 精简

### 2.1 Swin Encoder

ViT → Swin（patch=4, depths=(2,2,6,2), heads=(4,8,16,32), window=8, out_dim=256）。

**修复**：window attention 输出形状错误 `(4096,32) vs (128,128)`，加 `.contiguous()` + `.permute()` 替代 `.transpose()`。

### 2.2 笔画链分解 (`decompose_strokes.py`)

`#(-丨𠃍-一z)` 含多笔画需分解。迭代过程：

| 版本 | 方案                            | 问题               |
| ---- | ------------------------------- | ------------------ |
| 1    | 右结合二叉树 `⿻#(H)⿻#(Z)#(S)` | 子节点数不定       |
| 2    | N 叉符 `⿼` (U+2FFC)            | 不可用 2FFx        |
| 3    | `⌒` (U+2312)                    | `-` 本身就是修饰符 |
| 4    | **`[ ... ]` 括号 ✅**           | 最终方案           |

格式：

```
#(-一𠃊)    →  [ - #(H) #(SH) ]
#(-丨𠃍-一z)→  [ - #(S) #(HS) - #(H) z ]
#(H)        →  (atomic)
```

自定义运算符 `[`、`]`、`-` 加入 vocab；`z` 为闭包标记。

### 2.3 Vocab 精简

扫描 156,842 字符，收集 `#(...)` primitive：

| 步骤     | Primitives | Vocab size |
| -------- | ---------- | ---------- |
| 原始     | 219        | 247        |
| 去笔画链 | 69         | 97         |
| 仅 ASCII | **40**     | **64**     |

### 2.4 Dashboard

Chart.js 外部依赖加载失败 → 改为**纯 SVG 手绘**折线图，零外部依赖。

---

## Phase 3 — v2：SVG 数据源 + TreeSimilarityLoss

> 时间：2026-07-12
> 模型：`checkpoints/ids_ocr_baseline_best_2.pt`（668MB, epoch 19）
> 损失：TreeSimilarityLoss
> 改进：SVG 数据、相似度 loss、结构化 Dashboard

### 3.1 新数据源 `17.0.0.txt`

1.3GB，269,219 行，格式：`一_G\tM 1.15625 -8.703125...`

103,366 唯一字符：CJK(20,992) + Ext A(6,592) + Ext B(61,513) + Ext G+(13,429) + 部首笔画(2,840)。

变体映射（已验证）：

| 后缀                | IDS 后缀   | 出现次数 |
| ------------------- | ---------- | -------- |
| `_G`                | `.` (base) | 69,737   |
| `_T`                | `T`        | 60,106   |
| `_J`                | `J`        | 52,649   |
| `_P`/`_K`/`_H`/其他 | 对应字母   | 86,727   |

### 3.2 SVG 渲染

cairosvg → 128×128 灰度。

**关键修复 — alpha 合成**：RGBA 透明背景直接 `convert('L')` → 全黑。

```python
bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
img = Image.alpha_composite(bg, img).convert("L")
```

**IDS resolve 修复**：`db.get()` → 未 resolve（`⿱一亅`）。`db.resolve()` → stroke primitive（`⿱#(H)#(Sg)`）。

**Vocab 构建修复**：先 `decompose_ids_strokes()` 再扫 primitive，否则 `#(-丨𠃍-一z)` 被整体当一个 token。

### 3.3 TreeSimilarityLoss

```python
loss = CE x (1 - tree_similarity(pred, target))    # 合法
     = CE + 100                                     # 非法（加法惩罚）
```

`_tree_similarity` 递归比较：

| 层级      | 规则                                                                       |
| --------- | -------------------------------------------------------------------------- |
| Primitive | `H<->T`、`D<->N`、`S<->Sg` = 1.0                                           |
| Operator  | `⿰<->⿷<->⿸<->⿺<->⿼<->⿽` (0.95), `⿱<->⿵<->⿶<->⿸<->⿹<->⿽` (0.95) |
| 子节点    | 递归平均                                                                   |
| 不同类型  | 0.0                                                                        |

**踩坑 3 次**：

| #   | 问题                               | 修复                          |
| --- | ---------------------------------- | ----------------------------- |
| 1   | `CE x 100` -> CE 趋近 0 时惩罚消失 | 加法 `CE + 100`               |
| 2   | `ce=0; w=100` -> `0x100=0`         | `scale` + `add_penalty` 分开  |
| 3   | no_grad 内改 tensor -> 梯度链断    | 因子在 no_grad 算，外部 apply |

### 3.4 Dashboard

移除采样图片卡片，改为：

- **相似度曲线** — avg tree similarity
- **验证集预测表** — 缩略图 + 预测/目标 IDS + 相似度 %

### 3.5 测试 (v2, epoch 19)

```
文件         期望          预测（简化后）       结果
GCW-00001    ⿱不在        ⿱上⿰亻⿱丄八       ❌
GDM-00485    ⿱不顺        ⿱不⿰八卜          ❌
GZ-0061503   ⿱比一        ⿱比#(H)           ⚠️
GZ-2181409   ⿺更上        更                 ⚠️
GZ-3932501   ⿰㐅丂       ⿰㐅丂             ✅
T13-3D2E     ⿱不小        ⿱不𡭔             ⚠️
TC-3D69      ⿱丙比        ⿱丙匕             ⚠️
UK-30703     ⿱上肯        ⿱上肯             ✅
VN-F0005     ⿰会下        ⿰⿱#(-丿丶)𠫔下   ❌
VN-F207F     ⿱那不        ⿱...𡭔            ❌
```

10/10 合法 IDS，2 正确。仅 19 epoch，空间大。

---

## 模型版本一览

| 版本 | Checkpoint          | 日期   | 大小  | Loss               | 数据          | Encoder |
| ---- | ------------------- | ------ | ----- | ------------------ | ------------- | ------- |
| v0   | temp/...0.pt        | Jul 5  | 667MB | CE + 加权          | 字体 ~142k    | ViT     |
| v1   | temp/...1.pt        | Jul 6  | 667MB | CE + 加权          | 字体 ~142k    | Swin    |
| v2   | checkpoints/...2.pt | Jul 12 | 668MB | TreeSimilarityLoss | SVG 269k+字体 | Swin    |

## 关键教训

1. **SVG alpha** — cairosvg 输出透明背景，必须 composite 到白底
2. **加法 > 乘法惩罚** — CE->0 时乘法失效
3. **梯度链保护** — 不在 no_grad 内改 loss tensor
4. **Vocab 先分解** — 有笔画链时先 decompose_ids_strokes()
5. **IDS resolve > get** — resolve() 得到 stroke primitive
6. **后缀非字母序** — 需从数据学习 H, V, K, Q, T, P, J
7. **UCV 语境敏感** — 零假阳性 + 逐字符覆写效果更好

---

# 4. 部件级词表（component tokens）排查与修复

v3 引入「笔画 + 常用部件」混合词表后指标反而变差。排查结论：**模型没变差，是
评测口径和数据管线错了**。修复后同一份数据、同一预算下部件级已优于笔画级。

## 4.1 根因（按影响排序）

| # | 问题 | 影响 |
| - | ---- | ---- |
| 1 | `decompose_ids_strokes` 在 `[ … ]` 内插入空格 | 26.7 万条标签中 21,827 条（8.2%）解码后无法解析 |
| 2 | 解析器把算子后的 `[...]` 一律当 `bracket_param` | 笔画链 `⿸[#(P)#(S)]…` 的 `[` 被吃掉，标签解析失败 |
| 3 | `[...]` 参数内容（`1:`、`:-1`，12,658 条样本）无 token | 编码时被丢弃，模型永远学不会 |
| 4 | `tokenize` 对未知叶子 `i += 1` 静默跳过 | 词表不全时标签被悄悄截断 |
| 5 | 词表从未随 labels 重建 | 旧词表 → 大量 `<UNK>`，且看不出原因 |
| 6 | `train.py` 的词表算法与 tokenizer 不一致 | 构建与编码两端对不上 |
| 7 | 词表混入 `' - '`、`' b '`、`' x 0 '` 等 70 个垃圾 token | 无效 embedding 行 + id 位移 |
| 8 | `__init__` 允许重复 token 静默覆盖 id | 词表不可复现 |
| 9 | 训练/验证按 labels 行序切片 | 验证集是连续的码位段（`𬁻…𰕌`），与训练集强相关且不代表性 |
| 10 | 4 个 Dataset 各自重读 26.9 万行 labels | 每轮多 60s 纯 IO |
| 11 | `illegal_penalty=100` 作为常数加进 loss | 无梯度、把 loss 抬到 ~100，使 val_loss 与其他 run 完全不可比 |
| 12 | `CE × (1 − sim)` 用模型自己的 argmax 算 sim | 越接近正确答案梯度被压得越小，自我限速 |
| 13 | 用训练目标值（含 penalty/similarity）当 `val_loss` 汇报 | 23.2 vs 0.106 的对比毫无意义 |
| 14 | `log_interval` 配置未使用，每步写一行 | `training_log.jsonl` 涨到 75MB |
| 15 | `--resume` 参数存在但从未生效 | 断点续训实为空操作 |
| 16 | 只存 `_best.pt` | 崩溃即丢失全部进度 |
| 17 | checkpoint 不记录 `vocab_size` | 换词表后静默错位 |
| 18 | `data_root` 默认 `./data/images`（无此目录） | 默认参数直接不可用 |
| 19 | `_init_weights` 用 xavier 覆盖 `pos_embed` | 破坏位置编码的 0.02 初始化 |
| 20 | `generate` 在 `T > max_seq_len` 时截断上下文 | 丢掉 BOS、位置整体平移，与训练分布不符 |
| 21 | `generate` 对已结束的行继续采样 | 位置漂移 |
| 22 | `evaluate` 硬编码 `max_len=64` | 忽略 `gen_max_len` |
| 23 | `_tree_similarity` 无 `IDSBracket`/`IDSRef` 分支 | 相同笔画链相似度恒为 0 |
| 24 | `_tree_similarity` 叶子忽略变体后缀 | `口.` 与 `口T` 被当作完全一致 |
| 25 | `_resolve_node` 重建 Composite 时丢掉 `bracket_param` | resolve 过程静默丢失 `[1:]` |
| 26 | `resolve()` 无变体数量上限 | 深层字符的笛卡尔积可爆内存 |
| 27 | `partial_resolve` 同样无上限 | 同上 |
| 28 | `prepare_data.build_labels` 合并同一字符的所有变体取最短 | 把 A 变体的分解安到 B 变体头上 |
| 29 | `_simplify_ids` 顶层做 `[...]→#(...)` 字符串改写 | 部件级输出被破坏 |
| 30 | `_resolve_tree` 只用 `char + "."` | 忽略叶子的实际后缀 |
| 31 | `run_inference` 硬编码网络结构 | 换深度即 load_state_dict 失败 |
| 32 | 超过 `max_seq_len` 的标签被静默截断 | 笔画级有 10 条（最长 180 token）成为非法 IDS |

## 4.2 修复后校验

- 全部 267,571 条部件级标签：`unknown=0  invalid=0  non_idempotent=0`（修复前 `invalid=21,827`）
- 笔画级：`invalid=10`，全部是超过 `max_seq_len=128` 的极端字符（部件级最长 76 token）
- 新增 `tools/build_vocab.py`、`tools/eval_checkpoint.py`、`tools/ab_component_vs_stroke.py`
- 新增 `tests/test_component_tokenizer.py`（32 项回归测试）

## 4.3 等预算对照实验

同一架构、同一份 6 万样本、同样 epoch 数，分别用部件级 / 笔画级标签训练：

| 指标 | 部件级 | 笔画级 |
| ---- | ------ | ------ |
| pred 合法率 | 83.8% | 55.2% |
| exact match | 1.2% | 3.5% |
| 字符准确率（全 resolve 归一） | 1.5% | 3.5% |
| 平均树相似度 | 0.315 | 0.253 |

实验条件：64px、4 万样本、5 epoch、128 维、2+2 层。两者都严重欠拟合
（train ≈ val），因此 exact match 差异仍在噪声范围；部件级的优势体现在
**输出合法性**（83.8% vs 55.2%）和**结构相似度**（0.315 vs 0.253），
也就是「不会输出非法 IDS」。要判定 exact match 优劣必须跑满 200 epoch。

> 注意：`val_loss` / token CE 在两种词表间**不可比**，必须用「字符准确率」比较。

## 4.5 真正的瓶颈：部件词表太大，模型学不动

诊断结论：**部件不是没用，是「保留 1000 个部件」这个规模严重超配。**

同一批数据（2000 个字符 × 最多 2 个变体 = 4000 图，train 3600 / val 200），
同一套超参（128px / 192 dim / 3+3 层 / batch 32 / 30 epoch / lr 3e-4），
只改「保留多少个部件」，结果单调地先升后降：

| 保留部件数 | 词表大小 | 平均 token 数 | pred 合法率 | exact match | 树相似度 |
| ---------- | -------- | ------------- | ----------- | ----------- | -------- |
| 0（纯笔画）| 63       | 22.8          | 0.760       | 0.155       | 0.386    |
| **96（top-150）** | **156** | **10.2** | 0.855 | **0.220** | **0.448** |
| 158（top-250） | 218   | 10.2          | 0.895       | 0.175       | 0.433    |
| 499（top-1000）| 553  | 7.2           | 0.885       | 0.090       | 0.373    |

### 为什么

- 部件级把序列从 22.8 token 压到 7.2 token（**3 倍提速**），这是它的价值；
- 但它同时把分类问题从 63 类放大到 553 类。3600 张训练图摊到 499 个部件类
  上只有 **7 张/类**，而笔画是 57 张/类；
- 每个 token 的 CE 确实更低（0.835 × 7.2 ≈ 6.0 nat，笔画 0.415 × 22.8 ≈ 9.5 nat），
  即**平均意义上部件级更准**，但「整串完全正确」的概率反而更低 —— 类太多，
  模型在多个近似部件之间摇摆；
- 把部件收回到 top-150（96 个类，156 词表）后，两边的优势同时拿到：
  序列仍只有 10.2 token，类数是笔画级的 2.5 倍而不是 8.8 倍，exact match
  **0.220 vs 笔画 0.155，相对提升 42%**。

**所以原来效果更差的直接原因就是默认用了 top-1000**，那是曲线的最右端。

### 标签设计上的另一个噪音源

`labels.jsonl` 里每个变体（`_G`/`_T`/`_J`…）用的是**该变体自己的** IDS 条目，
于是同一个字的不同字形有不同的目标串：**53% 的样本** 属于「同字多目标」的组，
差异大多只是变体后缀（`乚.` vs `乚w`）。这是字型风格判别，不是识字，
部件级受它伤害更大，因为后缀本身就是一个部件 token。

`tools.canonicalize_labels` 把目标改成「每个字符一个规范目标」：
resolve 到部件级 → 去掉叶子后缀 → 取该字出现最多的那棵树。
处理后目标冲突从 53% 降到 **0**，目标串种类从 151,806 降到 101,927。

### 推荐的训练配方

```bash
# 1) 生成 top-150 部件表
python -m tools.count_components --top 150

# 2) 生成规范化部件级标签（同时生成对照用的笔画级标签）
python -m tools.canonicalize_labels --components top150 \
    --out labels_canon.jsonl --stroke-out labels_canon_stroke.jsonl

# 3) 训练
python -m model.train --data-root data_codecharts --labels labels_canon.jsonl \
    --run-name ids_ocr_components --epochs 100 --batch-size 64
```

## 4.4 现有 checkpoint 重测（同一 legacy 验证段，2000 样本）

`legacy-val` = 旧代码的验证段（未打乱、连续码位块），是这两个 checkpoint
唯一真正没见过的数据。旧 vocab 用 `sync_update.tar.gz` 里的原始文件复原，
id 顺序与 checkpoint 完全一致。

| 指标 | ids_ocr_components_best（部件级） | ids_ocr_baseline_best（笔画级） |
| ---- | -------------------------------- | ------------------------------ |
| target 合法率 | 1.0000 | 0.9755 |
| pred 合法率 | **0.9975** | 0.9585 |
| exact match | 0.6125 | **0.6910** |
| 字符准确率（全 resolve 归一） | 0.6150 | **0.6745** |
| 平均树相似度 | **0.8501** | 0.8262 |

**结论：部件级模型确实低了约 6 个点**，与观察一致。但这两个模型的训练过程
都受上面列出的 bug 影响，且影响方式不同：

1. 两个模型的 best epoch 都是用 `CE×(1−sim) + 100×非法率` 选出来的。
   该值几乎等于「非法输出比例」：部件级 val_loss≈23.2 → 约 23% 非法；
   笔画级 val_loss≈76.6 → 约 70% 非法。也就是说 **chosen epoch 主要按
   「输出能不能解析」挑的，而不是按准确率**。
2. 旧解析器把算子后的 `[#(...)]` 当参数吃掉。实测在各自的命中样本上：
   - 部件级：**7.7%** 的预测会被旧解析器判非法
   - 笔画级：**69.6%** 的预测会被旧解析器判非法
   两者都被罚，但笔画级被罚得更狠 —— 所以这个 bug 不能解释差距，只是
   说明两个 checkpoint 的选点都不可信。
3. 部件级训练集里 8.2% 的 target 解码后非法 → 这些样本跳过了相似度项。
4. 部件级词表里有 71 行垃圾 token（`' '`、`' - '`、`' x 0 '` …）。
5. 验证集是连续码位块，early stopping / 选点所依据的数据不代表性。

因此 6 个点的差距里有多少来自「词表本身」，目前无法从这两个 checkpoint
中分离出来；要定论必须用修好的管线重跑。

