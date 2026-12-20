# 全量训练集：从 `D:\AtomGit` 的图片—IDS 配对到新的训练（2026-12-19）

> **2026-12-20 更新**：本文 `full1`/`full_all` 的 Hanzihai/WS2024 数字使用旧评测器
> （不忽略 `{}` context），并且 Hanzihai 训练标签在 `labels.jsonl` 里与评测 gold
> 有 6,633 行方言不一致。修正后的口径、前 **20,000** 条测试集、v2 训练集与优化
> 结果见 [`2026-12-20-20k-clean-and-optimization.md`](./2026-12-20-20k-clean-and-optimization.md)。
> 修正评测器后（在旧 16k 上）：`full1` overall **0.7782** / unencoded **0.6348**，
> `full_all` overall **0.8013** / unencoded **0.6740**；WS2024 0.9382 / 0.9418。
> 当前最终干净模型是 `checkpoints/full2_synth_last.pt`：20k overall **0.8122** /
> unencoded **0.6638**，加 4-scale TTA+LA 2.5 后 **0.8283** / **0.6954**。

## 0. 一句话

现有训练集只用到 Unicode CJK 基本区..Ext I（代码表渲染），本次把
`D:\AtomGit` 中所有能配对的实体书影/字表图与 IDS 标签做成同一个 compact 训练集：
**717,121 张图**（**701,122 张** 保留历史 Hanzihai 16k 测试集不训练），
按字符数算覆盖 **URO + 全部扩展区 + 未编码的 Z/W/T/P/N 私有字形**。
新词表 4,275 → **10,737**，以 `compactPseudoFilt_best` 热启，开始 1 epoch 全量训练
`full1`。

## 1. 数据盘点（D:\AtomGit）

图片与 IDS 的来源有两大类：

1. `yedict-data/char/*.ndjson`：372,403 条字条；其中 172,764 条带 `i`/`i0`/`i1`/`i2`。
   这是标签的权威来源。
2. 图像来源：
   - `yedict-data/sprites_{u,kx,tg,bf,t,p,n,w}/manifest.ndjson`：雪碧图坐标表；
   - `open-data/{hanzihai,zh1.0,zh1.1}/sprites/manifest.ndjson`：字海/汉字海书影；
   - `open-data/.../{zh1.0,zh1.1,hanzihai}.ndjson`：`slot/ziid → char → IDS` 的索引。

标签方言与现有 compact 模型一致：字符在
`data_codecharts/labels_rec.jsonl` 中就用其递归/字符级标签；否则用该字条的
`i1`/`i0`/`i`/`ids_lv1`。例如：

- `U03400` (㐀)：`⿱卝*一*`（`labels_rec`）
- `T12279` (兙)：`⿺克*十*`（`labels_rec`）
- `WC0003`：`ユ`（`char.i`，未编码字形的字符级描述）
- `P80085`：`⿰丿⿻丨⿱<非>1B0026一`（`char.i`，含参数化写法）
- `ZI39E5`：`⿰土*玄*`（`labels_rec`；汉字海书影）

### 1.1 逐组数量

| 组 | 来源 | manifest 行数 | 有 IDS 的行数 | 无标签（丢弃） |
|---|---|---:|---:|---:|
| `u` | `sprites_u`（Unihan 各源风格） | 255,954 | **255,715** | 14 无标签 + 225 无裁剪坐标 |
| `kx` | `sprites_kx`（康熙字形） | 48,608 | **48,608** | 0 |
| `tg` | `sprites_tg`（通用字形） | 8,107 | **8,107** | 0 |
| `bf` | `sprites_bf`（八辅） | 2,501 | **2,500** | 1 |
| `t` | `sprites_t`（CNS/T 组） | 97,108 | **88,455** | 8,653 |
| `w` | `sprites_w`（W 组私有/异体） | 359,592 | **79,726** | 279,866 |
| `p` | `sprites_p`（P 组） | 46,631 | **4,772** | 41,859 |
| `n` | `sprites_n`（N 组） | 30,060 | **2,857** | 27,203 |
| `hz` | `open-data/hanzihai`（汉字海书影） | 102,434 | **70,961** | 31,473 |
| `zh10` | `open-data/zh1.0`（字海 1.0 书影） | 86,992 | **77,709** | 9,283 |
| `zh11` | `open-data/zh1.1`（字海 1.1 书影） | 86,993 | **77,711** | 9,282 |
| `v` | `sprites_v` | 29,613 | 0 | 无 `char.i` 标签，未纳入 |
| **合计** | | | **717,121** | |

- 只保留：`ids` 非空、解析/分词成功、词表可表达、token 长度 ≤ 94（模型
  `max_seq_len=96`）。**717,121 行全部通过，丢弃 0 行**。
- token 长度：p50=3，p95=6，p99=9，最大 44。
- 图像从雪碧图按 manifest 的 `(x,y,w,h)` 切成 128×128 PNG，写入
  `D:\ocr_full\yedict_all\images\<group>\<bucket>\...png`；共 717,121 张、1.84 GB。
  空白过滤阈值 `std < 3.0`，实际空白 0 张，失败 0 张。
- **历史 Hanzihai 16k 测试集**：`.scratch/_data/hanzihai_pairs_1_16000.ndjson` 的
  15,999 个 `ziid` 仍保留在 `labels.jsonl`，但另写
  `labels_no_hz16k.jsonl`（701,122 行）。`full1` 用后者训练，以便与历史
  Hanzihai 16k 数字直接比较；`labels.jsonl` 可随时用于“真正全量”的最终训练。
- **Ext J**：`labels_rec.jsonl` 里本来就有 4,404 行 Ext J；旧训练器硬编码剔除。新增
  `--all-chars` 后它们也进入训练，因此旧 Ext J holdout 不再有效；对外评测改用
  Hanzihai 16k / WS2024 / Novel-IDS。
- **标签曝光审计（重要）**：把新标签字符串与旧评测集比较：
  - WS2024 的 4,565 个 distinct IDS 串有 **1,408** 个出现在 `full1` 的训练标签里
    （`labels.jsonl` 为 1,440 个），主要来自 `w` 组（8,718 行）；旧 `labels_rec`
    的重叠为 0。因此 **WS2024 在 full1 下不再是 zero-shot**，0.9382 不能与旧
    0.9341 直接同年而语，只能算“行图未训练、但部分输出串见过”。
  - Hanzihai 16k 的 15,864 个 distinct 串有 **2,263** 个与新增训练标签重叠
    （unencoded 9,319 行中有 2,197 行、encoded 6,680 行中 76 行）；旧 `labels_rec`
    只重叠 37 个。`full1` 把 15,999 行本身排除在训练外，但其它书影中的同串/同形字
    仍可能被训练到，所以它是 **行级 held-out，不是严格 unseen**。

### 1.2 词表

`compact_vocab.txt` 的 4,275 个 token 按原顺序保留，追加新标签用到的叶字符、
primitive 与 bracket 参数：

| 项 | 数量 |
|---|---:|
| 旧词表 | 4,275 |
| 新增 component 字符 | 6,384 |
| 新增 `#(...)` primitive | 58 |
| 新增 `[...]` 参数 | 20 |
| **新词表 `temp/gen/full_vocab.txt`** | **10,737** |

热启 checkpoint：`compactPseudoFilt_best.pt` 的 `token_embed` / `lm_head` /
`lm_head.bias` 按旧 id 复制，多出的 6,462 行随机初始化，写成
`temp/gen/full_init.pt`。

## 2. 代码与复现

新增 `tools/build_yedict_full.py`：

```powershell
# 生成标签、词表、热启 checkpoint，并把 717k 张图切到 D: 盘
.venv\Scripts\python.exe tools\build_yedict_full.py `
    --out D:\ocr_full\yedict_all --workers 12

# 不进 git 的产物（约 1.84 GB 图 + 190 MB 标签）
#   D:\ocr_full\yedict_all\images\...
#   D:\ocr_full\yedict_all\labels.jsonl
#   D:\ocr_full\yedict_all\labels_no_hz16k.jsonl
#   D:\ocr_full\yedict_all\report.json
```

`tools/train_gen.py` 新增两个开关：

- `--all-chars`：训练时不再剔除 Ext J（base 与 mix 行都保留），用于全量训练；
- `--skip-eval`：只训练并保存 checkpoint，跳过训练循环里的 beam 评测（共享显卡/显存
  紧张时用，之后用 `tools/ws2024.py` 单独评测）。

复现 `full1`：

```powershell
.venv\Scripts\python.exe -m tools.train_gen `
  --data-root data_codecharts --labels labels_rec.jsonl `
  --mix-labels D:\ocr_full\yedict_all\labels_no_hz16k.jsonl `
  --extra-images D:\ocr_full\yedict_all,data_ws2024 `
  --holdout-labels D:\Github\ocr\data_ws2024\labels.jsonl `
  --vocab D:\Github\ocr\temp\gen\full_vocab.txt `
  --init-from D:\Github\ocr\temp\gen\full_init.pt `
  --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 `
  --batch-size 24 --lr 1e-5 --epochs 1 --all-chars --skip-eval `
  --workers 4 --amp bf16 --run-name full1
```

## 3. `full1` 训练配置与结果

| 项 | 值 |
|---|---|
| 初始化 | `temp/gen/full_init.pt`（由 `compactPseudoFilt_best.pt` 扩容词表） |
| 架构 | ViT-S/16 224px + 3 层 decoder，~30.5M 参数 |
| 基础集 | `data_codecharts/labels_rec.jsonl`（267,368 行，含 Ext J） |
| 混合集 | `D:\ocr_full\yedict_all\labels_no_hz16k.jsonl`（701,122 行） |
| 训练/验证 | 960,468 训练行 + 8,022 内域验证行；40,019 step/epoch（batch 24） |
| 优化 | lr 1e-5，cosine（warmup 500），bf16，AdamW |
| 显卡 | RTX 4060 Ti 8GB（本地），`--workers 4` |
| 时长 | **3,368 s（56 分钟）**；末段每 100 step ≈ 9 s |
| train loss | **0.1530**（最后 100 step 均值；首个 100 step 0.2324） |
| checkpoint | `checkpoints/full1_last.pt`（349 MiB，含 optimizer/scheduler） |
| 评测 | 训练时跳过；训练结束后另跑 Hanzihai 16k / WS2024 / Novel-IDS |

训练日志：`temp/full1.log`。注意 `train_gen.py` 默认 `--save-dir checkpoints`，
所以本 run 的 checkpoint 在 `checkpoints/` 而不是 `temp/gen/`；词表
`checkpoints/full1_vocab.txt` 已按 `vocab_for()` 的命名约定补上。

### 3.1 实测注意：训练循环外的评测需要 `no_grad`

第一次在 15,999 行 Hanzihai 上做全量 beam 评测时，`tools/eval_vs.py::predict`
没有 `@torch.no_grad()`，1000 个 batch 后 PyTorch 的 allocator **reserved** 显存
累积到 16–21 GiB（Windows/WDDM 会先溢出到共享内存，最后 OOM）。给 `predict` 与
`train_gen.eval_split` 加上 `@torch.no_grad()` 后仍会因缓存碎片增长；在 `predict`
每 8 个 batch 调一次 `torch.cuda.empty_cache()` 后，4,000 行的 reserved 从 15.9 GiB
降到 0.56 GiB（活动显存约 0.13 GiB），全量评测恢复稳定。这不是模型/数据问题。

### 3.2 评测结果（`full1`，beam 5，batch 16）

命令：

```powershell
.venv\Scripts\python.exe -m tools.ws2024 eval --ckpt checkpoints\full1_last.pt `
    --labels temp\hanzihai_16k --n 0 --beam 5 --batch 16 `
    --out temp\gen\full1_hz16k.json
.venv\Scripts\python.exe -m tools.ws2024 eval --ckpt checkpoints\full1_last.pt `
    --labels data_ws2024 --n 0 --beam 5 --batch 16 `
    --out temp\gen\full1_ws2024.json
```

**Hanzihai 16k**（`full1` 没有训练这 15,999 行；但其它书影中可能有同字形/同码位
的字，且 23.6% 的 unencoded 行 IDS 串已在训练标签中出现，所以它是行级
held-out，不是严格的 unseen）：

| 模型 | overall | encoded | unencoded |
|---|---:|---:|---:|
| GlyphStudio 0.1 | 0.8460 | 0.9325 | **0.7840** |
| compactStruct | 0.7590 | 0.9759 | 0.6035 |
| compactPseudoFilt | 0.7657 | 0.9771 | 0.6142 |
| **full1** | **0.7777** | **0.9772** | **0.6347** |

- `full1`：overall 12,443/15,999 = **0.7777**（lv1 0.7781）；encoded 6,528/6,680 =
  0.9772；unencoded 5,915/9,319 = **0.6347**；any@5 = 0.8783（lv0）。
- 相对 compactPseudoFilt：overall **+1.20** 点、unencoded **+2.05** 点；相对
  GlyphStudio 的 unencoded 仍差 **14.9** 点。全量数据带来了方向一致的提升，但
  “真实未编码字形”仍是主要短板。

**WS2024 全集**（4,674 行，beam 5；**有 30.8% 的 IDS 串已在新训练标签中，不再是
zero-shot**）：

- `full1`：vs_ids top1 **0.9382**（lv0）/ 0.9388（lv1），any@5 0.9673，
  strict 0.9401；历史 compactStruct 为 0.9341 / any@4 0.9647（旧集与训练标签
  重叠为 0）。
- 各子集：china-han 96.3%、china-zhuang 96.7%、rok 92.7%、sat 80.2%、
  tca 95.8%、uk 94.6%、utc 83.2%、v 94.7%。

> 结论：全量训练（含 yedict 真实书影、Ext J、W/T/P/N/Z 未编码字）把
> Hanzihai unencoded 从 0.614 提到 0.635，同时 WS2024 没有回退（0.938）。
> 距离 GlyphStudio 的 unencoded 0.784 仍有明显差距，下一步应继续增加真实
> 未编码字形标注与多 epoch/结构数据，而不是继续在旧 16k 上打补丁。
> Novel-IDS 全量评测因 depth-3 的 beam 搜索 CPU 极慢未在本轮跑完
> （`temp/full1_novel.log`）；需要时用较小的 `--stride` 或 beam 1 重跑。

### 3.3 最终“全部数据” run：`full_all`

`full1` 为保留 Hanzihai 16k 对照而少了 15,999 行，严格说不是全部。随后启动的
`full_all` 使用 `labels.jsonl`（717,121 行）做第二 epoch：

```powershell
.venv\Scripts\python.exe -m tools.train_gen `
  --data-root data_codecharts --labels labels_rec.jsonl `
  --mix-labels D:\ocr_full\yedict_all\labels.jsonl `
  --extra-images D:\ocr_full\yedict_all,data_ws2024 `
  --holdout-labels D:\Github\ocr\data_ws2024\labels.jsonl `
  --vocab D:\Github\ocr\temp\gen\full_vocab.txt `
  --init-from D:\Github\ocr\checkpoints\full1_last.pt `
  --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 `
  --batch-size 24 --lr 5e-6 --epochs 1 --all-chars --skip-eval `
  --workers 4 --amp bf16 --run-name full_all
```

训练行 976,467（259,346 codechart + 717,121 yedict），40,686 step / **2,771 s
（46 分钟）**，train loss **0.1383**；日志 `temp/full_all.log`，checkpoint
`checkpoints/full_all_last.pt`（349 MiB）。**注意：这个 run 训练了 Hanzihai 16k，
因此它的 Hanzihai 分数不能再当 held-out 指标**；对外比较仍用 `full1`。

| 集合 | full1 | full_all | 说明 |
|---|---:|---:|---|
| Hanzihai 16k overall | 0.7777 | 0.8009 | `full_all` 已训练这些行，in-domain |
| Hanzihai 16k unencoded | 0.6347 | 0.6739 | 同上，非 held-out |
| Hanzihai 16k encoded | 0.9772 | 0.9780 | 同上 |
| WS2024 vs_ids | 0.9382 | **0.9418** | 两者都有 30% 字符串曝光 |

`full_all` 的 WS2024：vs_ids 0.9418（lv1 0.9420），any@5 0.9703，strict 0.9431。
最终产物建议：`checkpoints/full_all_last.pt` 作为**全量生产模型**；
`checkpoints/full1_last.pt` 作为**保留 Hanzihai 16k 对照的论文口径模型**。

## 4. 算力调研（结论）

完整报告与来源：[`2026-12-19-gpu-rental.md`](./2026-12-19-gpu-rental.md)。

针对本项目（当前 ViT-S/16 224px、~30M 参数、约 1M 图/epoch，本地 4060 Ti 实测
约 0.084 s/step，1 epoch ≈ 56 分钟）：

- **当前阶段不必租卡**：本地 4060 Ti 能跑；租卡主要用于更大显存/并行实验。
- 要试云：**AutoDL 4090 24GB ¥1.98/h**（稳妥）、**算家云 4090 青春版 ¥1.24/h**
  或 **PPIO 4090 Spot ¥1.16/h**（可中断，需每 200–500 步存 checkpoint）。
- 384px / ViT-B：**算家云 4090 48G ¥2.68/h** 或 **共绩 L40S 48GB ¥4.98/h**；
  长期跑可用 **矩池 A100 40G ¥2.80/h**。
- **不建议为当前 20–30M 模型租 H100**（PPIO Spot ¥11.88/h），显存和算力都过剩。
- 上传数据不要开着 GPU 实例传；用无卡/CPU 模式或离线对象存储，打包成大文件。

## 5. 已知限制

1. 标签来自 yedict 的 `char.i` 与 `labels_rec` 两套方言；少数未编码字条只有
   单字符或近似部件标签（如 `ユ`、`コ`），约占 0.2%，未额外清洗。
2. `sprites_t/w/p/n` 中大量图像没有 IDS，本次没有纳入；`sprites_v` 没有字条级
   IDS，也未纳入。若后续补到这些标签，可直接在同一构建脚本里加一个 source。
3. 汉字海 102,434 条书影里 31,473 条既无 `char.i` 也无 Unicode `char/code` 可查，
   暂未纳入；它们此前是伪标签/自训练的对象。
4. `full1` 仍保留了 Hanzihai 16k 不训练，所以并非最终“全量”；`labels.jsonl`
   已包含那 15,999 行，可在需要时再跑一版包含全部数据的 `full_all`。
