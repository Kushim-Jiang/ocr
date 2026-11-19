# 外部 image-to-IDS 模型审计（2026-11-19）

目标：把第二章列出的直接输出 IDS / 类似结构的系统落到工作区，确认哪些能跑，
并在同一批 holdout 图上做一次小规模 smoke test。结论先行：

- **能跑的只有 3 个**：本项目、GlyphStudio 0.1.0、han2ids v0.5。
- **DTRNet 只有代码，没有公开 checkpoint**；已 clone 到 `temp/external/DTRNet`。
- **Lin et al. (IVCNZ 2025) 和 IDSpect (arXiv 2609.37569) 没有找到公开代码或权重**，
  目前无法复现或对比。
- 100 行 smoke test 只用于确认管线，不是正式 benchmark；正式数字仍以全量 4,405 行为准。

## 1. 可运行系统

| 系统 | 本地路径 | 权重 | 说明 |
| --- | --- | --- | --- |
| 本项目 `vitnest2_best` | `temp/gen/vitnest2_best.pt` | 25.1 M | 224 px，beam 4，`tools/eval_vs.py` |
| GlyphStudio 0.1.0 | `temp/gs/models/ids/` | `model.pt` + `ensemble_1.pt` | 2 模型，beam 4；第三方包 |
| han2ids v0.5 | `temp/h2i_ckpt/han2ids-v0.5.pt` | 39.2 M | 字符级词表，greedy；公开权重 |

GlyphStudio 的 Unicode 头（`temp/gs/models/unicode/model.onnx`，101,997 类 CTC）也在，
但它不是 description system，本表不计。

### 100 行 smoke test

同一批图：`data_codecharts/labels_extj.jsonl` 前 100 行。评分：
`tools.structure.Normalizer.with_labels(labels_extj)`；`vs_char` 是预测是否描述 gold 字符，
`vs_ids` 是预测是否描述 gold 标签。

| 系统 | 解码 | `vs_char` | `vs_ids` |
| --- | --- | --: | --: |
| 本项目 `vitnest2_best` | beam 4 | 0.9500 | 0.8800 |
| GlyphStudio `model.pt + ensemble_1.pt` | beam 4 | 0.9800 | 0.8100 |
| han2ids v0.5 | greedy | 0.7500 | 0.6500 |

这 100 行的排序与全量 4,405 行一致：GlyphStudio 的字符准确率最高，但 `vs_ids` 受一层
分解语言限制；本项目在 `vs_ids` 上领先；han2ids 两项都低。样本小，不作正式结论。

复现命令：

```powershell
.venv\Scripts\python.exe -m tools.eval_vs --ckpt temp/gen/vitnest2_best.pt `
  --n 100 --source hi --batch 8 --out temp/external/results/ours100.json

.venv\Scripts\python.exe temp\gs\bench_gs.py --samples 100 --batch-size 8 --beam 4 `
  --checkpoints model.pt ensemble_1.pt --dump temp/external/results/gs100.json

.venv\Scripts\python.exe temp\gs2\eval_han2ids.py --n 100 --batch-size 8 `
  --dump temp/external/results/h2i100.json
```

统一评分脚本（读三个 dump，套同一张 Normalizer）：

```powershell
@'
import json
from tools.structure import Normalizer

labels = {json.loads(l)['file']: json.loads(l)
          for l in open('data_codecharts/labels_extj.jsonl', encoding='utf-8') if l.strip()}
norm = Normalizer.with_labels('data_codecharts/labels_extj.jsonl')
for name, path, char_key in [
    ('ours', 'temp/external/results/ours100.json', None),
    ('gs', 'temp/external/results/gs100.json', None),
    ('h2i', 'temp/external/results/h2i100.json', 'char'),
]:
    rows = json.load(open(path, encoding='utf-8'))
    c = i = 0
    for r in rows:
        p = r.get('pred') or ''
        composed = r[char_key] if char_key else labels[r['file']]['composed']
        c += bool(p and norm.same(p, composed))
        i += bool(p and norm.same(p, labels[r['file']]['ids']))
    print(f'{name}: n={len(rows)} vs_char={c/len(rows):.4f} vs_ids={i/len(rows):.4f}')
'@ | .venv\Scripts\python.exe -
```

## 2. 只有代码、没有权重：DTRNet

- 仓库：<https://github.com/BNU-ERC-ITEA/DTRNet>
- 本地：`temp/external/DTRNet`，commit `323eea5`（2026-11-07）。
- 权重：**没有**。`configs_new_visualC3_textline/rec/dtrnet/DTRNet.yml` 里
  `pretrained_model` 和 `checkpoints` 都是空；仓库没有 releases，也没有 `.pth`。
- 数据：README 给了百度网盘 `DTRNet_dataset.zip`（train/test LMDB），不是权重。
- 仓库里有一个 2026-08-07 的 issue，标题是 “Release DTRNet checkpoints and dataset
  on Hugging Face”（<https://github.com/BNU-ERC-ITEA/DTRNet/issues/1>），至今 0 条回复，
  状态 open。
- 因此目前只能读代码和词表（`tools/utils/dict/visual_c3_ids/`），不能推理。

## 3. 找不到代码/权重

### Lin, Wang, Hung, IVCNZ 2025

- 论文：*Transformer-Based Approaches to Description Sequence Generation for Chinese
  Characters*，DOI `10.1109/IVCNZ67716.2025.11281838`。
- 摘要明确说从 glyph images 生成 IDS / description sequence，并比较 stroke 与 component
  的空间信息。
- 检索 IEEE、Semantic Scholar、OpenAlex、GitHub 作者名与标题，**没有找到代码或权重**。
- 这是目前最接近“直接输出 IDS”的正式论文，但不能直接跑。

### IDSpect, arXiv 2609.37569

- 论文：*Decompose Radicals, Then Reward: Fine-Grained Inspection for Accurate Chinese
  Text Rendering*。
- 方法里有一个 **expert IDS recognizer**：SVTRv2 encoder + Transformer/NRTR decoder，
  在 IDSynth-1M（100 万张渲染图）上训练，直接预测 IDS token。
- 但论文的产物是 reward / 训练方法；HTML 与 arXiv 页面没有代码、权重或数据链接。
- 作者 GitHub 账号下也没有对应仓库。
- 因此只能引用它的方法描述，不能把它的 recognizer 拉下来当 baseline。

## 4. 对论文的影响

Related Work 里不能写“没有正式论文”或“我们是第一篇”：Lin et al. 已经是正式论文，
DTRNet 是 ACM MM 2026，IDSpect 也明确训练了 IDS recognizer。能站住的表述是：

> 这些工作证明了 image-to-IDS 可行；我们研究的是 open-vocabulary 单字任务、
> unseen-character 评测和 description-level protocol。公开可跑的实现只有
> GlyphStudio 与 han2ids，DTRNet / Lin et al. / IDSpect 的权重没有公开。

如果要把 DTRNet 变成可跑的 baseline，需要作者释放 checkpoint，或按 README 在
Visual-C3 上重训（数据在百度网盘，训练配置是双卡，当前 8 GB 单卡不现实）。
