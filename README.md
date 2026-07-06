# IDS Parser

A parser for [yi-bai/ids](https://github.com/yi-bai/ids) — Ideographic Description Sequences with MIT license.

## Quick Start

```python
from idsparser import load_ids, get_ids

# Load the database
db = load_ids("ids/ids_lv0.txt")
# → IDSDB(156702 entries)

# Look up a character
get_ids(db, "亣")
# → {'亣.': ['⿱丶.丌*'], '亣J': ['⿱丶s丌*']}

# Look up a specific variant
get_ids(db, "亣.")
# → {'亣.': ['⿱丶.丌*']}

# Look up the base form (no suffix → *)
get_ids(db, "井")
# → {'井*': ['⿻廾.一.']}
```

## Data Model

All node types are **hashable** `frozen dataclass`:

| Type                             | Meaning                 | Example       |
| -------------------------------- | ----------------------- | ------------- |
| `IDSLeaf('丶', '.')`             | Character + suffix      | `丶.`         |
| `IDSLeaf('丌', '')`              | Character, base form    | `丌*`         |
| `IDSComposite('⿱', (a, b))`     | IDC operator + children | `⿱丶.丌*`    |
| `IDSPrimitive('H')`              | Primitive shape         | `#(H)`        |
| `IDSRef('一')`                   | Self/variant reference  | `{一}`        |
| `IDSBracket('1:')`               | Bracket parameter       | `[1:]`        |
| `IDSExpr(node, suffix, context)` | Full expression         | `{一}#(T)(t)` |

## Recursive Resolution

Resolve a character all the way down to primitive strokes:

```python
# 亣. = ⿱丶.丌*
#   → 丶.  = #(D)   (primitive dot)
#   → 丌*  = ⿹丅丿
#     → 丅 = ⿱一.丨
#       → 一. = #(H) (horizontal)
#       → 丨  = #(S) (vertical)
#     → 丿  = #(P)   (left-falling)
# Final: ⿱#(D)⿹⿱#(H)#(S)#(P)

trees = db.resolve("亣.")
for t in trees:
    print(t)
# → ⿱#(D)⿹⿱#(H)#(S)#(P)
```

## Working with AST Nodes

```python
from idsparser import load_ids, get_ids
from idsparser.parser import IDSLeaf, IDSComposite

db = load_ids("ids/ids_lv0.txt")

expr = get_ids(db, "井*")["井*"][0]  # IDSExpr
root = expr.node                     # IDSComposite('⿻', ...)

# Walk the tree
def collect_leaves(node):
    if isinstance(node, IDSLeaf):
        return [str(node)]
    if isinstance(node, IDSComposite):
        result = []
        for child in node.children:
            result.extend(collect_leaves(child))
        return result
    return [str(node)]

collect_leaves(root)
# → ['廾.', '一.']
```

## Loading Other Levels

```python
db_lv1 = load_ids("ids/ids_lv1.txt")
db_lv2 = load_ids("ids/ids_lv2.txt")
```

---

# IDS OCR — 图片生成与模型训练

将 IDS（Ideographic Description Sequences）渲染为 128×128 灰度图，并用神经网络训练端到端的 OCR 模型。

## 数据生成

```bash
# 生成 10 万条 labels（仅文字，快速）
python generate.py --count 100000 --labels-only

# 生成 + 渲染图片
python generate.py --count 1000 --render --font serif

# 渲染已有 labels 的图片
python generate.py --render --labels data/train/labels.jsonl
```

生成的数据格式 (`data/train/labels.jsonl`)：

```json
{ "file": "syn_000000.png", "ids": "⿰⿱#(-丿丶)⿻...", "composed": "⿰月木" }
```

- `composed` — 合成 IDS（未编码的新字）
- `ids` — lv0 拆到笔画的完整 IDS 序列（训练 label）

### 组字策略

1. **IDC 频率加权** — IDC 运算符按真实 lv0 数据库的频率选取：

   ```
   ⿰ 55%  ⿱ 25%  ⿸ 6%  ⿺ 3%  ⿳ 3%  ⿴ 1%  ⿵ 1%  ⿲ 1%  ⿹ 1% …
   ```

2. **位置频率加权** — 每个结构每个位置上的部件按真实数据概率选取
   - ⿰ 左边: 氵 5% / 口 4% / 木 4% / 扌 4% …
   - ⿱ 上部: 艹 18% / 𥫗 7% / 穴 4% / 雨 3% …
   - ⿸ 包围: 疒 25% / 广 15% / 厂 6% / 尸 5% …

3. **学习型布局** — 部件位置从 GlyphWiki dump 的 78,922 个样本中学习

## 渲染引擎

两种渲染后端：

### 1. kage-engine + GlyphWiki 字型数据（高质量，推荐）

从 `temp/dump/dump_newest_only.txt` 加载 Bézier 曲线数据，使用 kage-engine 渲染。

```python
from ids2img.renderer import IDSRenderer

r = IDSRenderer(glyphwiki_dump="temp/dump/dump_newest_only.txt", font_cls=Serif)
img = r.render_ids("⿰日月", image_size=128)
img.save("output.png")
```

两种字体风格：
| 字体 | 类 | 说明 |
|------|----|------|
| **Mincho（明朝体）** | `Serif` | 有鱗（ウロコ）装饰，横细竖粗 |
| **Gothic（ゴシック）** | `Sans` | 等宽直线，干净简洁 |

### 2. 笔画抽象渲染（未编码的合成字符）

```python
from tools.generate_training_data import render_ids_tree

img = render_ids_tree("⿰#(H)#(S)", 128)
```

## 模型训练

```python
# 从零开始训练
python train.py --data-root data/train --epochs 100

# 增量训练（从 checkpoint 继续）
python train.py --data-root data/train_v2 \
    --resume checkpoints/ids_ocr_baseline_best.pt \
    --epochs 50 --lr 1e-4
```

### 模型架构

| 组件    | 结构                                                |
| ------- | --------------------------------------------------- |
| Encoder | ViT (patch_size=8, embed_dim=256, depth=6, heads=8) |
| Decoder | Transformer (depth=6, heads=8, causal LM)           |
| 输入    | 128×128 灰度图                                      |
| 输出    | lv0 IDS token 序列                                  |

### 增量训练

训练过程保存完整 checkpoint（权重 + 优化器状态 + 配置），通过 `--resume` 可随时续训或在新数据上继续训练：

```bash
# 第一阶段
python train.py --data-root data/batch1 --epochs 100

# 第二阶段（新数据）
python train.py --data-root data/batch2 \
    --resume checkpoints/ids_ocr_baseline_best.pt \
    --epochs 50 --lr 1e-4
```

## 项目结构

```
ocr/
├── generate.py           # 数据生成入口
├── train.py              # 训练入口
├── ids2img/              # IDS → 图片渲染
│   ├── layout.py         #   学习型布局引擎
│   ├── renderer.py       #   kage-engine 集成
│   ├── glyphwiki.py      #   GlyphWiki 数据加载
│   └── engine.py         #   高层接口
├── model/                # OCR 模型
│   ├── model.py          #   ViT + Transformer
│   ├── tokenizer.py      #   IDS 分词器
│   ├── dataset.py        #   数据加载
│   └── train.py          #   训练循环
├── idsparser/            # IDS 解析库
├── tools/                # 工具脚本
├── temp/
│   ├── dump/             #   GlyphWiki 字型数据
│   ├── kage-engine-dev/  #   kage-engine Python 版
│   └── idskage-master/   #   IDS → Kage 格式
└── ids/                  # IDS 数据库
```
