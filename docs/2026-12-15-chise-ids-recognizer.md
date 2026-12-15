# CHISE / IDS recognizer：把 27B VLM 用提示词包成 IDS 生成器的脚本（2026-12-15）

日期：2026-12-15
对象：<https://gitlab.nijl.ac.jp/CHISE/ids-recognizer>（NINJAL GitLab，`CHISE` 组，project id 39611）
相关：[`docs/2026-12-11-openglyph-omni-eval.md`](./2026-12-11-openglyph-omni-eval.md)（另一条 VLM 路线）

## 0. 一页结论

1. **它不是训练出来的模型，是一个提示词管线。** 仓库里没有权重文件；`ids-recognizer.py`
   （约 1,900 行）把 22 组位置例句和 23 个位置标签（`left/right/above/below/surround-from-upper-left/…
   inserted-from-right`）拼进提示词，让一个**通用 VLM** 输出「包围框 + 部件 + 位置」的 TSV，
   再用大量 Python `if/match` 规则把位置映射回 IDC 算子（`⿰⿱…`）并拼成 IDS。
2. **本机跑不了，而且这不是装个依赖的事。** 入口文件第一行 `import mlx.core`，依赖
   `mlx` / `mlx-vlm`，README 明写只支持 Apple Silicon；默认 VLM 是
   `mlx-community/Qwen3.5-27B-heretic-8bit`（27B、8-bit，约 27 GB 权重，需要 ≥32 GB 统一内存的
   Mac）。本机是 Windows + RTX 4060 Ti 8 GB，两条都不满足。
3. **没有可引用的公开数字。** 仓库没有 release 说明、没有 issues/MR/wiki、CI 的 3 条 pipeline
   全部 failed/canceled、`v6.9` tag 只是 main 的当前提交；唯一的评测工具是一个 Emacs Lisp
   脚本 `utils/ids-result-eval.el`，且它按 **CHISE 数据库的 `ideographic-structure`** 归一化，
   不是我们的 `vs_char` / `vs_ids` 尺子。作者没有发布任何 accuracy。
4. **它也不是一个固定系统的可复现定义**：`--model` 是命令行参数，默认值在两个分支里不同
   （main：Qwen3.5-27B-heretic；hybrid：`froggeric/Qwen3.6-27B-Uncensored-Heretic-v2-MLX-8bit`），
   结果随所选 VLM 变化。仓库没有 LICENSE 字段。
5. **对论文：不能进定量表**，应作为「LLM/VLM 被提示成 IDS 生成器」这条相关工作的一个实例来引用；
   这一点我们的 Related Work 里目前没有对应段落（只有 LLM-based OCR 的一段）。
6. **如要一个数字**：唯一忠实的做法是在 Apple Silicon（≥32 GB）上装 `mlx-vlm` 跑默认模型；
   或者把 `run_VLM` 换成 transformers 用本机能跑的更小 VLM（`temp/openglyph_omni` 里是
   OpenGlyph-Omni，5.4 GB、Qwen3.5-0.8B 基座的专门 OCR 模型；要通用 VLM 得另下比如
   Qwen2.5-VL-3B-Instruct，约 7 GB——HF 缓存里目前只有一个空占位）跑同一套提示词——那只是
   「管线设计在弱 VLM 下的表现」，**不是 CHISE 系统的分数**，只能当探针。

---

## 1. 仓库事实

| 项 | 值 |
| --- | --- |
| project | `CHISE/ids-recognizer`，id 39611，public |
| 创建 | 2026-06-19 |
| 最后活动 | 2026-08-14 |
| 分支 | `main`（f7cc1dac，2026-07-17，tag `v6.9` 同提交）、`hybrid`（482d7a3e，2026-08-14） |
| 作者 | MORIOKA Tomohiko `<tomo.git@chise.org>`（ChangeLog 每条都是他） |
| main 文件 | `README.md`（19 行）、`ChangeLog`、`ids-recognizer.py`（111 KB / 1,900 行）、`utils/ids-result-eval.el` |
| hybrid 新增 | `stage1.py`（72 KB）、`stage2.py`（40 KB）、`vlm_ocr.py`（把 VLM 调用抽出）、重写入口 |
| 依赖 | `mlx`、`mlx-vlm`（README：`uv pip install -U mlx-vlm`） |
| 权重 | **仓库内没有任何权重**；VLM 从 Hugging Face 的 `mlx-community/...` 拉 |
| 默认模型 | main：`mlx-community/Qwen3.5-27B-heretic-8bit`；README 示例：`mlx-community/diffusiongemma-26B-A4B-it-8bit`；hybrid：`froggeric/Qwen3.6-27B-Uncensored-Heretic-v2-MLX-8bit` |
| 许可 | GitLab 的 license 字段为空，仓库无 LICENSE 文件 |
| release / issues / MR / wiki | 无；3 条 CI pipeline 均失败或取消 |

历史脉络（ChangeLog）：2026-06-20 最初是两个按模型命名的脚本（Qwen3.5-27B 与
diffusiongemma-26B），06-22 合并成 `ids-recognizer.py`，06-26 起陆续加入
`merge_*` / `retry_prompt` / 位置规则；07-10 新增 Emacs 评测脚本；hybrid 分支
（08 月）把流程拆成 stage1（部件检测）与 stage2（递归结构），把 VLM 调用收到
`vlm_ocr.py`。

## 2. 一条字形要经过什么

每张图至少两次 VLM 调用，重试与合并还会加：

1. **先问整字**：`character_prompt`（日文：「对汉字做 OCR，返回结果字符」）。
2. **再问部件**：`prompt_ja6p_s`（日文：「找出构成汉字的所有部件，按 `X0 Y0 X1 Y1 部件 位置`
   的 TSV 输出」），附 22 组位置例句。
3. **解析 TSV** → `Component_Text` / `Component_Position` 列表。
4. **位置 → 算子**：`detect_ids()` 用大量 `case` 规则把位置组合映射成 IDC（如
   `left+right → ⿰`、`above+below → ⿱`、`left+lower-left → ⿺`、`full-surround+enclosed → ⿴/⿵/⿹…`），
   规则里还夹着按具体部件字（`辶`、`門`、`勹`、`麻`…）的特例。
5. **合并 / 重试**：`merge_left_and_right`、`merge_above_and_below` 等会裁剪子区域再调 VLM 认一次；
   两半的包围框退化成同一块、或位置组合可疑时，换 `retry_prompt_L2R_ja` / `retry_prompt_A2B_ja`
   （按左右 / 上下两种顺序重问）再试。
6. **候选规则**：若整字识别结果恰好是一个部件，或单个部件标为 `full-surround`，就直接返回整字；
   最后输出「字符」或「IDS」二者之一，写 `*_ids.txt` / `*_full.txt`、`*.prompt`、`*.txt` 并缓存，
   已有 `*_ids.txt` 的图直接跳过。

`utils/ids-result-eval.el` 的评测口径：读结果 buffer，按 `hanzi-normalize-char`
（大量异体映射）归一化，再与 CHISE 的 `ideographic-structure` 比较，输出
TP/FP/FN/TN、Accuracy/Precision/Recall/F。**这和本仓库的 `Normalizer` 不是同一套等价类**，
即便跑出数字也不能直接放进我们的表。

## 3. 为什么不能像 han2ids 那样复测

| 需要 | 本机 |
| --- | --- |
| `mlx` / `mlx-vlm` 运行时 | 只在 Apple Silicon（macOS）。入口 `import mlx.core`，Windows/Linux 连 import 都过不去 |
| 27B 8-bit VLM（约 27 GB） | RTX 4060 Ti 8 GB，装不下；CPU/内存也不够 |
| 固定的可下载 checkpoint | 没有：`--model` 自由指定，默认值 main 与 hybrid 不同，且默认是社区 fine-tune 的
「uncensored/heretic」模型，不是官方 Qwen 发布 |
| 已发布的评测拆分 / 结果 | 无 |
| 许可 | 仓库无 LICENSE |

所以它和 12-11 那篇 OpenGlyph-OCR-IDS 的处境一样（MLX-only，见
`docs/2026-12-11-openglyph-omni-eval.md` §3.3），但更彻底：OpenGlyph-OCR-IDS 至少有一套
自己的 MLX 权重（只是我们没移植），这里连权重都不存在，模型是第三方通用 VLM。

## 4. 如果一定要一个数字，有两条路

| 路 | 做法 | 得到的是 | 代价 |
| --- | --- | --- | --- |
| **忠实** | 在 Apple Silicon（≥32 GB）上 `uv pip install -U mlx-vlm`，用默认 Qwen3.5-27B-heretic-8bit 跑 `ids-recognizer.py` | CHISE 这套提示词 + 这个 27B VLM 的实际分数 | 需要一台 Mac：27B 8-bit ≈ 27 GB 下载，每图至少 2 次 VLM 调用，重试/合并可能到 3–5 次；200 行约几小时 |
| **替代** | 把 `vlm_ocr.run_VLM` 的 10 行换成 `transformers` 推理，用本机跑得动的 VLM（`temp/openglyph_omni` 的 OpenGlyph-Omni，或下载 Qwen2.5-VL-3B-Instruct）跑同一套提示词/规则 | 「提示词 + 位置合并」这条**管线设计**在小 VLM 下的表现 | 本机就能跑；小 VLM 的 TSV/日文指令遵循会大幅拖累，**分数不能归给 CHISE 系统**；也要防止把管线失败误读成「VLM 不会 IDS」 |

替代路线能回答的问题只有一个：**这条管线的瓶颈在 VLM 还是在 `detect_ids` 规则**。若要做，应明确写成
"reimplementation, 3B backbone"，并以它作探针而不是 baseline。

## 5. 对论文 / 路线的影响

1. **定量表不加它**：没有权重、没有数字、没有固定模型、无许可——四条都不满足一个可复现基线的
   最低要求。我们的 `tab:measure` 已经列了 GlyphStudio / han2ids（都有公开权重），保持现状。
2. **Related Work 可以加一句**（现在 §2 的 "LLM-based OCR" 段只引了 Donut/GOT 这类整字转写）：
   CHISE 的 `ids-recognizer` 是公开可见的「把通用 VLM 提示成 IDS 生成器」实践——先让 VLM 报部件和
   位置、再用规则拼 IDS——它证明了这条路被认真做过，但没有给出可引用的数字；这正是我们
   "描述任务需要专门模型"论点的旁证。引它时要注明是软件仓库（无同行评审、无结果），不是论文。
3. **一个可验证的观察**：它把**位置**显式当作中间变量（23 个位置标签 → IDC），这与我们的
   "位置敏感的编码器"那条结论同向；同时它把位置判断交给 VLM 而不是架构，说明这条路的成本
   全在 VLM 的指令遵循上。若将来要试「VLM 做部件+位置、小模型拼 IDS」的混合方案，这个仓库
   是最接近的公开模板。

## 6. 本地存档与复现

下载到 `temp/chise_ids/`（不入版本库，按仓库惯例）：

| 文件 | 来源 |
| --- | --- |
| `main_ids-recognizer.py`、`main_README.md` | main 分支 |
| `ids-result-eval.el` | main 分支 `utils/` |
| `stage1.py`、`stage2.py`、`vlm_ocr.py`、`hybrid_ids-recognizer.py` | hybrid 分支 |

```powershell
# 取回同一批文件
Invoke-WebRequest -Uri https://gitlab.nijl.ac.jp/CHISE/ids-recognizer/-/raw/main/ids-recognizer.py -OutFile temp\chise_ids\main_ids-recognizer.py
Invoke-WebRequest -Uri https://gitlab.nijl.ac.jp/CHISE/ids-recognizer/-/raw/hybrid/stage2.py -OutFile temp\chise_ids\stage2.py
```

本地核对（不运行模型，只做静态检查）：

```powershell
# 入口依赖与默认模型
Select-String temp\chise_ids\main_ids-recognizer.py -Pattern '^import mlx','--model'
# 评测脚本依赖 CHISE 的 ideographic-structure
Select-String temp\chise_ids\ids-result-eval.el -Pattern 'ideographic-structure'
```
