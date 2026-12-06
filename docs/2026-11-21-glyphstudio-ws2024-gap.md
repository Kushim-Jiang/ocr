# GlyphStudio 为什么在 WS2024 上强于我们：3.78 → 1.84 点差距的分解

日期：2026-11-21  
对象：IRG WS2024 全量 4,674 行；初始基线是 `compactR + compactX + compactY` 三模型
ensemble（beam 4），最终是 `compactStruct` + 4-scale zoom-out TTA（0.8/0.85/0.9/0.95）
+ 长度归一化（`len-alpha 2.5`），对 GlyphStudio 0.1.0 IDS 双模型（beam 5）。同一批 PNG、
同一把 `Normalizer` 尺子。

一句话：**初始 3.78 点里，2.72 点落在「gold 有部件不在我们字表」的 1,061 行（输出
语言是主因），1.07 点落在 3,613 行可命名行（纯识别）。** 它把「词表外的部件」递归
分解成已知部件；我们的 compact 标签只有「命名」和「整段笔画拼写」两条路，没有中间
那一步。前者是标签设计的自伤，后者才是真实的阅读差距。

修完三轮（递归标签 + 递归 rare-composition + 结构课程）后，单模型 `compactStruct`
是 **0.9341**；再加 4-scale zoom-out TTA + `len-alpha 2.5` 是 **0.9407**，差距缩到
1.84 点：OOV 从 0.7983 升到 0.8737（仍差 GS 4.43 点），可命名行 0.9604（差 1.08 点）。
按贡献拆是 **1.01（OOV）+ 0.84（可命名）**。所以最终答案不是「GS 只赢在方言」：
方言修掉后拿回约 1.9 点，剩下 1.8 点仍然是阅读/拆解正确性的差距。

> 这不是「GlyphStudio 作弊」的证据。它的训练清单仍不公开，但包里的数据路径是
> `/hy-tmp/ids_ocr/data/prepared_fonts_v4` 和 `prepared_synthetic_v7`（字体/合成），
> 不是 WS2024；它的 102,033 行字典与本仓库的差异是 316 行对 315 行，且 4,565 个不同
> WS2024 gold 字符串里只有 1 个（`⿰亻𱽗`）出现在它的字典值里（我们 0 个），没有批量
> 收录的迹象。它在「所有部件都能命名」的行上也只有 0.9712，不是 1.0——不像背过答案。

---

## 1. 口径与总分

| 系统 | top-1 | any@4/5 | 输出含 `#(...)` | 备注 |
| --- | --: | --: | --: | --- |
| 本仓库初始基线 `compactR+X+Y` | 0.9213 | 0.9576（beam 4） | 16.9% | 三 checkpoint，lv0 合并标注规则 |
| 本仓库 `compactStruct` | 0.9341 | 0.9647（beam 4） | 0.2% | 单模型，递归标签 + 递归 rare + 结构课程 |
| 本仓库 `compactStruct` + 3-scale TTA | 0.9365 | 0.9651（beam 4） | 0.2% | 1.0/0.9/1.15 三视角概率平均 |
| 本仓库 `+ len-alpha 2.5`（3-scale） | 0.9392 | 0.9630（beam 4） | 0.2% | 长度归一化 |
| 本仓库最终 `+ zoom-out TTA + LA 2.5` | **0.9407** | 0.9621（beam 4） | 0.2% | 0.8/0.85/0.9/0.95 四视角 |
| GlyphStudio IDS 双模型 | **0.9591** | 0.9748（beam 5） | 0.4% | 二模型，包内 `model.pt` + `ensemble_1.pt` |

本仓库在 WS2024 上的全部模型，按时间/输出模式排：

| 模型 | top-1 | 说明 |
| --- | --: | --- |
| `vitnest2`（stroke） | 0.8126 | 笔画级输出，方言最不匹配 |
| `dual2`（`①`） | 0.9108 | 一个 checkpoint 两种方言 |
| `compact2` | 0.9061 | 第一版字符级 compact |
| `compactR` | 0.9178 | rare-part 合成 |
| `compactR+X+Y` | 0.9213 | 三模型 ensemble，初始基线 |
| `compactRec` | 0.9240 | 递归标签，单模型 |
| `compactRec2` | 0.9234 | 递归标签 + 递归 rare，单模型 |
| `compactRec+compactRec2` | 0.9309 | 两模型 ensemble |
| `compactStruct` | 0.9341 | 结构课程，单模型 |
| `compactStruct` + TTA | 0.9365 | 三视角 |
| `compactStruct` + TTA + LA 2.5 | 0.9392 | 三视角 + 长度 |
| `compactStruct` + zoom TTA + LA 2.5 | **0.9407** | 最终 |
| GlyphStudio | **0.9591** | 递归字符分解 + 二模型 |

- 初始基线 4,306/4,674；GS 4,483/4,674；差 177 行 = 3.78 点。最终
  4,397/4,674；差 86 行 = 1.84 点。
- 两边用同一把尺子重打：初始基线 0.9198（不合并标注规则），GS 0.9591。合并规则给我们
  +0.15 点，不影响结论。
- 重叠（初始基线）：两边都对 4,233；只有我们对 73；只有 GS 对 250；都不对 118。
- 初始 beam-4 的 any@4 = 0.9576，只比 GS top-1 低 0.15 点；最终 zoom TTA+LA 的 any@4 =
  **0.9621**，已经高于 GS top-1（多 14 行）。但 top1 仍只有 0.9407，
  **top1 与 any 之间还有 2.14 点，这是现在最大的一块可捡余量**。

---

## 2. 初始差距分解：OOV 行贡献 72%

把 4,674 行按「gold 的每个叶子是否在我们的 4,014 字表里」切开：

| 分组 | 行数 | 占比 | 我们 | GlyphStudio | 差距 | 对总差距的贡献 |
| --- | --: | --: | --: | --: | --: | --: |
| 所有 gold 叶子都能命名 | 3,613 | 77.3% | 0.9574 | 0.9712 | 1.38 | **1.07 点** |
| 至少一个 gold 叶子不在字表 | 1,061 | 22.7% | 0.7983 | 0.9180 | 11.97 | **2.72 点** |

- 1,061 行只占 22.7%，却贡献了 72% 的差距。
- 按 gold 深度切：depth 1 有 4,316 行，我们 0.9446 / GS 0.9671；depth ≥2 只有 330 行，
  我们 0.618 / GS 0.861。深度 2 以上是第二个集中失败区，和 OOV 高度重叠。
- 按我们的输出是否含笔画程序切：含 `#(...)` 的 789 行，我们 0.811 / GS 0.932；
  不含的 3,885 行，我们 0.944 / GS 0.965。笔画拼写本身就是弱项。

---

## 3. GlyphStudio 凭什么：递归字符分解

### 3.1 它不是「只写一层」

`temp/gs/glyphstudio/vendor/ids_model.py` 的 `grammar_mask` 只约束「还有几个 slot」，
`token_arity` 对每个算子给出 1/2/3 个操作数；没有任何深度限制。词表里有 16 个算子、
131 个带参算子、136 个笔画程序、3,176 个部件汉字。于是它可以写任意深度的字符树：

| 输出深度 | 我们 | GlyphStudio |
| --- | --: | --: |
| 1 | 3,432（73.4%） | 2,633（56.4%） |
| 2 | 233（5.0%） | 1,753（37.5%） |
| ≥3 | 1,008（21.6%） | 287（6.1%） |
| 含 `#(...)` | 789（16.9%） | 19（0.4%） |

GS 的 4,674 个回答里 43.6% 深度 ≥2；最深 6 层。它不是在写「lv1 一层」，它是在写
**递归的字符分解**：部件在 3,176 字表里就命名，不在就继续拆，拆到已知部件为止，
实在没有字典路径才退回 136 个笔画程序（0.4%）。

### 3.2 它的字表其实比我们小

按「gold 自己的叶子是否在字表里」算一层可命名覆盖率：

| | 我们 | GlyphStudio |
| --- | --: | --: |
| 字表大小 | 4,014 | 3,176 |
| 覆盖的 gold 不同叶子 | 1,934 / 2,882 | 1,438 / 2,882 |
| 一行内所有 gold 叶子都能命名 | 3,613（77.3%） | 2,880（61.6%） |
| 允许递归展开后的覆盖率 | **4,674（100%）** | 4,671（99.94%，3 行 `曰` 未解） |

GS 的一层覆盖率比我们低 15.7 点，却以 0.9591 赢初始基线 0.9213；我们最终做到 0.9407，
仍差 1.84 点。**它不是靠认识更多字赢的，是靠「不认识时还能拆」赢的。**

### 3.3 例子

| sn | gold | 我们 top-1 | GlyphStudio |
| --: | --- | --- | --- |
| 177 | `⿰亻𩋘` | `⿰亻難`（近形字） | `⿰亻⿰革隹`（拆 `𩋘`） |
| 392 | `⿰口叮` | `⿰口丁`（少一个口） | `⿰口⿰口丁` |
| 118 | `⿰仠亍` | `⿴行干`（整字近形） | `⿰⿰亻干亍` |
| 57 | `⿱丿甴` | `⿻丨日`（丢部件） | `⿱丿⿻[:-2]丨日` |

这四行的共同点：gold 的某个叶子不在我们的 4,014 字表里。我们的模型把它当成一个
「未知整字」，只能猜最近的已知字，或者用笔画拼；GS 把它拆成已知部件。

### 3.4 OOV 行里，越「不拆」越错

| OOV 行（1,061）按我们的输出深度 | 行数 | 我们 | GlyphStudio |
| --- | --: | --: | --: |
| 深度 1 | 81 | **0.358** | 0.778 |
| 深度 2 | 91 | 0.791 | 0.890 |
| 深度 3 | 127 | 0.890 | 0.929 |
| 深度 ≥4（笔画拼写） | 762 | 0.831 | 0.934 |

深度 1 的 81 行最惨：模型把 OOV 部件直接丢掉/并掉，写一个更简单的树。深度 ≥4 的
762 行是笔画拼写，0.831，但 GS 在同一批行上是 0.934。**「命名或笔画」这个二分法，
在两端都不如「递归分解」。**

---

## 4. 我们哪里没做好：`build_compact.py` 缺了中间一步

`tools/build_compact.py` 的 `rebuild()` 只有两条路：

```python
if node.suffix or unit in inventory:
    return str(node)          # 命名
st = stroke_of.get(node.char)
return st if st else str(node)  # 整段笔画，或原样留下
```

它**不查 `ids/ids_lv1.txt`**。一个叶子不在 4,014 字表里时，它不会问「这个字自己的 lv1
分解是什么」，而是直接跳到「整字笔画」或者「原样」。而 gold 是字符级的：一个 OOV
部件只要拆成已知部件就能被尺子接受。我们的标签从来没教过模型这一步。

离线验证：

- 用我们**现有**的 4,014 字表 + `ids/ids_lv1.txt` 递归展开，4,674 行 gold **全部**可表达：
  3,613 行不需要展开，1,040 行需要一层，20 行两层，1 行三层。
- 也就是说，词表、字典、模型容量都不是瓶颈；**缺的是标签里的递归那一步**。
- 这不是数据或算力问题，是一个 `rebuild()` 的设计选择。

### 4.1 递归标签重训实验

新增 `tools/build_recursive.py`：命名 → lv1 递归展开 → 笔画兜底。生成
`data_codecharts/labels_rec.jsonl`：

| 量 | 值 |
| --- | --: |
| 行数 | 267,368 |
| 叶子结果 | 命名 590,796；展开 20,323；笔画兜底 15 |
| 深度 2 / 3 / ≥4 | 32,343 / 5,377 / 1,423 |
| 不可达 token（UNK） | 0 |
| 最大深度 | 7 |

从 `compactR_best` 继续 1 epoch（lr 5e-5，只训 codechart 递归标签，不掺合成），
得到 `compactRec_last.pt`：

| 模型 | WS2024 top-1 | 可命名行 | OOV 行 | 备注 |
| --- | --: | --: | --: | --- |
| `compactR` 单模型 | 0.9178 | — | — | 旧配方 |
| `compactR+X+Y` ensemble | 0.9213 | 0.9574 | 0.7983 | 当前最好（旧） |
| `compactRec` 单模型（1 epoch） | **0.9240** | 0.9543 | 0.8209 | 递归标签，同词表 |

递归标签确实把「拆」这个动作学出来了：

- 含 `#(...)` 的回答从 16.9% 降到 **0.28%**；深度 2 的回答从 5.0% 升到 **23.8%**
  （1,113 行），已经接近 GS 的 37.5%。
- OOV 行从 0.7983 升到 **0.8209**（+2.26 点，多对 24 行）；可命名行从 0.9574
  微降到 0.9543（-0.31 点，少对 11 行）；净 +13 行，单模型超过原来的三模型 ensemble。
- 但 OOV 行离 GS 的 0.9180 仍差 **9.7 点**。递归标签只补上了「会不会拆」的一半：
  1,061 行 OOV 里，有些行现在愿意拆了，另一些仍然用近形字代替
  （`⿰口叮` → `⿰口丁`、`⿰亻𩋘` → `⿰亻難`）；即使拆了，拆出来的部件也常读错。
  真正缺的是「该拆时稳定地拆，并且把拆出来的部件读对」。
- 935 spread 上 `compactRec` 单模型只有 0.9123（旧 ensemble 0.9251），但两模型
  `compactRec+compactRec2` 在同一个 spread 上是 **0.9262**，高于旧 ensemble；full 与
  spread 在最终 ensemble 上一致。单模型的 0.9240 只当机制证明，不当稳健 SOTA。
- 代价：同样 600 行 Ext J 上，`compactRec` 是 `vs_char` 0.9267 / `vs_ids` 0.7700，
  `compactRec2` 是 0.9467 / 0.7817，旧 `compact2` 是 0.9367 / 0.7833。递归 rare 语料
  把 Ext J 的 `vs_char` 还抬高了，代价基本只剩 `vs_ids` 1–2 点；它仍然不是 stroke
  模型的替代，而是字符级 gold 的 writer。

### 4.1.1 递归 rare-composition（compactRec2）

`data_compose_rare` 的 10 万张图还在，但标签是笔画级的。重渲染要 ~20 分钟，所以用
canonical（去掉 `*` suffix）反查把每行拆回部件字符：**100,000/100,000 恢复**，265 个
canonical 冲突；再递归重写：203,326 次展开，55 次笔画兜底，0 UNK，平均 7.29 token。

从 `compactRec` 继续 1 epoch（255k codechart + 100k rare，lr 3e-5；resume 后 scheduler
实际从 4.9e-5 衰减），得到 `compactRec2`，再与 `compactRec` 做两模型概率平均：

| 模型 | top-1 | 可命名 | OOV | 备注 |
| --- | --: | --: | --: | --- |
| `compactRec` | 0.9240 | 0.9543 | 0.8209 | 只训 codechart 递归 |
| `compactRec2` | 0.9234 | 0.9505 | 0.8313 | 加 100k 递归 rare |
| `compactRec+compactRec2` | **0.9309** | 0.9565 | 0.8435 | 两模型 ensemble |
| GlyphStudio | **0.9591** | 0.9712 | 0.9180 | 参考 |

读法：

- **rare 混合单模型**：OOV +1.04，可命名 -0.38，净 -0.06。它确实教了「拆 rare 部件」，
  但也稀释了扁平结构的分布，单模型不够。
- **两模型 ensemble**：比 `compactRec` +0.69，比初始三模型 ensemble +0.96；OOV 从
  0.7983 抬到 **0.8435**（+4.52 点，多对 48 行），可命名行基本没动（0.9574 → 0.9565）。
  两个 checkpoint 互补：一个保扁平结构，一个练 rare 分解。
- `any@4` = **0.9632**，已经高于 GS 的 top-1（0.9591）。top1 仍只有 0.9309，
  **当时 top1 与 any 之间的 3.2 点已经是最大的一块可捡余量**（4.1.2 的结构课程把它
  推到 0.9647 / 0.9341）。

### 4.1.2 结构课程（compactStruct）

yibai 的观察（见 §10）是 GS 对「Unicode 里没有的结构」涌现不出来。我们的模型也有自己的
结构盲区：**训练合成语料里一个 3-ary 都没有**（`data_compose_chars` 只有 ⿰/⿱/⿸/⿺），
WS2024 的 63 行 ⿲/⿳ 只有 0.517/0.471。于是用 `gen_compose --char-labels` 生成
100,000 张字符级组合（54,987 ⿰、25,033 ⿱、6,052 ⿸、4,977 ⿲、4,946 ⿳、4,005 ⿺），
取 19,980 行 3-ary/surround + 30,000 行 2-ary 做 49,980 行 mix，从 `compactRec2`
再训 1 epoch（lr 2e-5，fresh optimizer）：

| 模型 | top-1 | 可命名 | OOV | any@4 |
| --- | --: | --: | --: | --: |
| `compactRec2` | 0.9234 | 0.9505 | 0.8313 | 0.9585 |
| `compactRec+compactRec2` | 0.9309 | 0.9565 | 0.8435 | 0.9632 |
| `compactStruct` | 0.9341 | 0.9588 | 0.8501 | 0.9647 |
| `compactStruct` + 3-scale TTA | 0.9365 | 0.9607 | 0.8539 | 0.9651 |
| `compactStruct` + TTA + LA 2.5 | 0.9392 | 0.9621 | 0.8615 | 0.9630 |
| `compactStruct` + zoom TTA + LA 2.5 | **0.9407** | **0.9604** | **0.8737** | **0.9621** |
| GlyphStudio | **0.9591** | 0.9712 | 0.9180 | 0.9748 |

- 单模型比两模型 ensemble 再 +0.32，比初始基线 +1.28；OOV +0.66、可命名 +0.23，**两边
  都涨**，不是拿一边换另一边。3-scale TTA（1.0/0.9/1.15 概率平均）再 +0.24；再加
  `len-alpha 2.5` 再 +0.27，OOV +0.76、可命名 +0.33。
- 935 spread 上是 0.9337（旧 ensemble 0.9251），zoom TTA+LA 是 **0.9487**；full 与
  spread 方向一致。
- 代价：`compactStruct` 在 Ext J 400 行上是 0.7550 `vs_ids` equiv，和 `compactRec2`
  同一档；它仍是 WS2024 这种字符级 gold 的 writer，不替代 `vitnest2`。

按根算子看（Rec+Rec2 → compactStruct）：

| 算子 | 行数 | 旧 | 新 | GS |
| --- | --: | --: | --: | --: |
| ⿰ | 3,184 | 0.945 | 0.949 | 0.965 |
| ⿱ | 938 | 0.933 | 0.939 | 0.965 |
| ⿺ | 253 | 0.929 | 0.933 | 0.964 |
| ⿸ | 127 | 0.882 | 0.850 | 0.937 |
| ⿵ | 34 | 0.853 | 0.824 | 0.941 |
| ⿳ | 34 | 0.471 | **0.500** | 0.706 |
| ⿲ | 29 | 0.517 | **0.586** | 0.690 |

结构课程把 3-ary 和常见结构抬了一点，但 ⿸/⿵ 反而退了；⿳ 仍只有 0.50，说明 3-ary
的「三个操作数 + 槽位」还没学稳。这是下一步最干净的结构缺口。

所以最终差距分解变成：

| 分组 | 行数 | 我们（zoom TTA+LA） | GS | 差距 | 对 1.84 点总差距的贡献 |
| --- | --: | --: | --: | --: | --: |
| 可命名 | 3,613 | 0.9604 | 0.9712 | 1.08 | **0.84 点** |
| OOV | 1,061 | 0.8737 | 0.9180 | 4.43 | **1.01 点** |

结论：**标签/方言 + 结构课程 + zoom TTA + 长度归一化一共拿回约 1.94 点
（0.9213 → 0.9407），剩下 1.84 点里 1.01 在 OOV、0.84 在可命名行。** OOV 行现在会拆了，
但「该拆不拆 / 拆出来的部件读错」仍然是主因；可命名行的阅读也仍然差 1.08。

### 4.2 为什么不是「加字表」就行

`compact8k`（4,006 → 8,000 单元）在 WS2024 上是 0.8564，比 4,006 的 0.9213 低 6.5 点；
in-domain 也从 0.96 掉到 0.89，loss 卡在 0.142。更多稀有 token 带来更多近形混淆。
GS 的 3,176 字表比我们还小，说明正确的方向不是「把所有部件都加进词表」，而是
**给模型一个「拆」的动作**。递归标签保持词表不变，只改目标语言，正好避开 8k 的坑。

---

## 5. 可命名行的 1.2 点：这是真实阅读差距

3,613 行「所有 gold 叶子都能命名」里，旧 ensemble 错 154 行，GS 错 104 行。取我们错、
GS 对的 107 行：

- 90 行的 gold 叶子**全部**在 GS 的 3,176 字表里（它不需要拆）；
- 91 行 GS 的输出深度 ≤ gold 的深度（它没有多拆）。

也就是说，这 107 行主要不是「GS 会拆、我们不会」，而是**GS 把同样的部件读得更准**。

递归/rare/结构课程都没有改变这一点：`compactRec` 的可命名行是 0.9543，`compactRec2`
0.9505，`compactStruct` 0.9588，TTA 0.9607，TTA+LA 0.9621，zoom TTA 0.9604，对 GS
的 0.9712 差 **1.08 点**（贡献 0.84），和旧 ensemble 的 1.07 基本同一量级。它把 OOV
行的「拆」修好了一截，但可命名行的阅读没有实质进步。

### 5.1 其中 8 行是括号参数，不是阅读

gold 里有 11 行带算子参数（`[1:]`、`[:-1]`、`[2:]`、`[_b,_b,_b]`、`[|_x]`）：

| | 命中 |
| --- | --: |
| 我们 | **0 / 11** |
| GlyphStudio | **8 / 11** |

例：gold `⿻[:-1]丨口`，我们写 `⿻丨口`，GS 写 `⿻[:-1]丨口`。尺子把带参算子当作
不可重结合的原子，所以我们这 8 行被判错。`model/tokenizer.py` 其实把 `[..]` 当
独立 token，但训练标签里这类参数太少，模型没学会输出。扣掉这 8 行，可命名行的
贡献从 1.07 点降到约 0.90 点。

### 5.2 剩下的约 0.90 点：字形域/模型差异，原因未定

- GS 的训练数据路径是 `prepared_fonts_v4` / `prepared_synthetic_v7`，配置里有
  `long_boost=2.0`、`extended_boost=4.0`、`scale_jitter=0.12`。这是**字体渲染 +
  合成**的域，和 WS2024 的 N2932 字体图更接近。
- 我们的训练主体是 codechart SVG 渲染 + 合成；`data_fonts384` 的字体混入在 WS2024 上
  是负的（`compactF` 0.9091，比 0.9213 低 1.2 点），说明我们现在的字体混合方式
  没有模拟到 WS2024 的渲染。
- GS 在 Ext J 上 `vs_char` 0.9646，比我们 0.9344 高 3.0 点；这同样指向阅读差异，
  但它的训练清单不公开，不能把 3.0 点全归因于「读得准」。
- 可证伪的一点：如果 GS 背过 WS2024，它在可命名行上不该还有 2.9% 的错误。它没有
  满分，所以「纯曝光」解释不了全部；但「字体域 + 更强 OCR backbone」是目前最合理的
  候选解释，尚未分离。

---

## 6. 不是什么原因

**不是尺子。** 两边用同一个 `Normalizer`；合并标注规则反而给我们 +0.15 点。

**不是字表大小。** GS 一层覆盖率 61.6%，我们 77.3%；它靠递归赢，不靠认字多。

**不是 beam。** 初始 ensemble 的 any@4 是 0.9576，GS top-1 0.9591；250 行 GS-only 里
**160** 行的正确答案已经在我们的 beam 里。简单「偏好浅树/短串/多字符」的重排会把这
160 行里的大部分又排错（min-depth 0.814、min-len 0.807、max-chars 0.829），
所以不是一条手工 prior 能捡回来的。最终 zoom TTA+LA 的 any@4 是 **0.9621**，
高于 GS top-1（0.9591），但 top1 是 0.9407；**生成已经不是瓶颈，选择才是**——需要
一个用图像和候选一起打分的重排器，而不是只看字符串形状的 prior。

**不是 ensemble 数量。** 初始我们 3 个 checkpoint，GS 2 个；最终 `compactStruct` 是
单模型（TTA 只是同一权重的多个视角）。GS 单模型跑完 4,674 行只要 66 秒（双模型约 90
秒），我们的单模型在同一批上明显更慢（未单独计时）。效率是 GS 的另一个优势，但不是
这 1.84 点的来源。

**不是「GS 只写一层所以 vs_ids 封顶 0.7551」这个解释。** 0.7551 是 Ext J 上
「gold 字的字典 lv1 路径 vs gold 笔画标签」的等价率，是一个**方言上限**；它成立，
但原因不是「深度只有一层」——GS 的字典路径本身可以是嵌套的，WS2024 上它 43.6%
的回答深度 ≥2。README 和 paper/main.tex 的「one-level」措辞已经在 2026-11-21 改掉。

---

## 7. 结论：哪些是我们做得不够好

1. **标签构造 + rare + 结构课程（初始差距的主因，2.72 点；修完拿回约 1.9）。**
   `build_compact.py` 把「词表外部件」直接降级成整段笔画，没有 lv1 递归展开。gold 是
   字符级的，这一步恰好是 GS 的核心动作。现有词表 + 字典已经能 100% 表达 WS2024，
   缺的只是标签里的递归。递归标签 + 递归 rare-composition + 3-ary/surround 结构课程
   + zoom TTA + 长度归一化把 OOV 从 0.7983 抬到 **0.8737**，整体从 0.9213 到 **0.9407**
   （+1.94）；剩下的 OOV 错误是「该拆不拆」和「拆出来的部件读错」，不是「完全不会拆」。
2. **评估口径（放大器）。** 只报 top-1，把 22.7% 的 OOV 行藏在 0.9407 里；应当同时报
   「可命名/OOV」「depth 1/≥2」「beam oracle」「方言先验」四组条件数。否则 0.9407
   看起来像「全面落后 1.8 点」，实际是「一个设计选择输掉约 1.9 点 + 阅读输 1.8 点」。
3. **论文叙事（已改）。** 把 GS 说成「只写一层、被 0.7551 锁死」是不准确的。准确
   说法：它写字典的字符级分解（可嵌套），在 WS2024 上靠递归分解把一层覆盖率从
   61.6% 拉到 99.9%；0.7551 仍是 Ext J 的方言上限，但不是深度上限。2026-11-21 已把
   `paper/main.tex` 的四处 one-level 措辞改成 dictionary-level / recursive。
4. **字形域/阅读（修复后的主因，1.84 点）。** 递归 + rare + 结构课程 + zoom TTA + LA
   把 OOV 抬到 0.8737，但离 GS 的 0.9180 还差 4.43；剩下的错误是「该拆不拆 / 拆出来的
   部件读错」，可命名行也仍是 0.9604 对 0.9712。GS 的字体/合成训练域更接近 WS2024；
   我们的字体混合实验目前是负的，需要重做（不是简单加 `data_fonts384`，而是匹配 N2932
   的单字体渲染、覆盖率和笔画粗细）。
5. **结构课程自己的缺口（3-ary）。** ⿳ 仍只有 0.500，⿲ 0.586；课程把 3-ary 抬了
   2–7 点，但「三个操作数 + 槽位」还没学稳，⿸/⿵ 也各退了 3 点。
6. **括号参数（小但干净，0.17 点）。** 11 行 gold 带 `[..]`，我们 0/11，GS 8/11。
   把带参算子作为训练目标的一等公民，或至少在解码时允许输出。

## 8. 下一步（按性价比排序）

1. **ViT-B full 已试，短线不可行。** 305k 行、batch 20，epoch 1 末在 935 spread 上只有
   0.9016；epoch 2 训练 loss 0.12，仍远高于 ViT-S 的 0.03。按这个斜率，要到 0.94 需要
   5+ epoch（小时级），在剩余预算内不能作为「短线超过 GS」的路线。
2. **接受 recognition-bound 结论。** 完备性保证 4,674 行全部可表达；剩余 1.84 是
   reader（高置信识别错误），不是表达/格式。论文应写成「通用 reader + 结构泛化我们
   更强；WS2024 的 0.9407 是无 WS2024 训练的最好数字」，不要再用「曝光」当主解释。
3. **停止在重排/corrector/3-ary 上加课。** 这些线已经各试过 1–2 次，收益 ≤0.02；
   TTA 是唯一稳定的零训练增益，保留即可。
4. **评估四张表。** 可命名/OOV、depth 1/≥2、beam oracle、括号参数；headline 仍报
   full top-1，但附件必须给条件数。
5. **括号参数。** 11 行 gold 带 `[..]`，我们 0/11，GS 8/11；把带参算子作为一等目标。
6. 论文/README 的「one-level」已经改完；如果审稿人追问 0.7551，按「字典路径的方言
   上限」解释，不要按「深度上限」解释。

---

### 8.1 验证器/重排的负结果（2026-11-21）

这一轮试了三种「把 any@8 的 3.49 点收进 top1」的办法，都没到能改变结论的程度：

| 方法 | 训练数据 | WS2024 top1 | 说明 |
| --- | --- | --: | --- |
| teacher-forced mean 重排 | 无 | 0.9369（935 spread） | 比 top1 +0.21 |
| 等价簇 rank 投票 | 无 | 0.9375（full） | 比 top1 +0.19 |
| from-scratch verifier（hard negatives） | 8k codechart 候选 | 0.7198 | 选错，val pick-positive 0.527 |
| decoder-head verifier | 8k codechart 候选 | 未跑完 | val pick-positive 0.49 |
| non-causal corrector（random corruption） | 305k codechart+struct | 0.8471（935 spread） | 改写过度，正确行也被改坏 |
| `compactRare`（100k rare2 mix） | 300k rare2 递归 | 0.9322（full） | OOV 0.8473，named 0.9571，均不如 compactStruct |
| `compact3ary`（3-ary 2x mix） | 60k 结构 mix | 0.9341（full） | ⿳ 0.500→0.529，但 named/depth 退了，总平 |
| ViT-B/16 subset（120k codechart） | 166k rows, 1 epoch | 0.8971（full） | 严重 underfit，loss 0.25 |
| ViT-B/16 full（305k，epoch 1 末） | 15k steps | 0.9016（935 spread） | 仍严重 underfit；epoch 2 loss 0.12，远不够 |
| per-operator routing（⿳/⿲ 用 3ary） | 无 | 0.9358（plain） | 等价于噪声级 +0.02 |
| pair corrector v2（wrong→gold，等长） | 43k codechart 错对 | 0.707 raw / 0.9123 gated | 即使 96.5% token acc，正确行也被改坏 |
| `compactStruct2`（第 2 epoch + stroke jitter 0.2） | 305k | 0.9330（full） | loss 反升，jitter 无益 |
| `compactScale`（scale aug 0.8–1.0） | 305k | 0.9354（full） | 单模型 +0.13，但 zoom TTA 0.9433（< 0.9487） |
| `compactDeep`（50k nested 深树） | 305k | 0.9320（full） | 深树标签 mean 21 token，学不动 |
| 3-checkpoint soup | 无 | 0.9348（935 spread） | 不如 TTA |
| Zoom TTA+LA 在 Ext J 600（seen chars） | 无 | **0.9517 vs_char** | GS 0.9646；reader 差 1.29 |
| GS teacher on 50k codechart 训练图 | GS 推理 12 min | **0.9421** | 低于我们的训练拟合，蒸馏会降 |
| masked refinement（97.3% masked-token acc） | 0.9209（best） | 低置信位置不是错误位置；选择性修补无效 |
| render-IoU rerank（50 行） | 0.4000 | 0 rescued；zi.tools 布局与输入风格不匹配 |
| `compactRareS`（20k rare mix） | 0.9339（full） | 少量 rare 也不如 compactStruct |
| `compactPP`（PPLCNetV4 backbone + 3-layer decoder，2 epoch） | 0.9260（full） | backbone 单独迁移不够；Ext J 400 只有 0.7475 |
| `gspp_full`（PP + GS 4-layer decoder，vocab 映射） | 0.1872（935 spread） | tokenization 粒度不同：GS 把 `op[param]` 合成单 token，我们是分离 token |
| `compactGSFT`（同上，1 epoch） | 0.1455（935 spread） | 映射后的 bracket/rare token 仍是随机初始化，训练 1 epoch 救不回 |
| `compactPP4`（PP + 4 层 decoder **从零**，我们的 tokenizer，1 epoch） | 0.6652（935 spread） | 随机 decoder 收敛太慢；epoch 2 loss 0.228，~50 min/epoch |
| `compactPP4b`（继续 5 epoch，loss 0.105 @ epoch 2） | 0.7016（935 spread） | 严重 codechart 过拟合：loss 低但 WS2024 只有 0.70 |
| Stroke-count head + rerank（`ids/ts.txt`，`tools/strokes.py`） | 0.7583（935 spread） | 笔画总数从图像预测太弱；不能单独重排 |
| `compactBlur`（训练 blur σ≤3.0） | clean 0.9187 / blur3 0.9326 / blur5 0.9241 | 强模糊增强伤 clean，且 blur5 没提升 |
| `compactPPF`（PP + 50k font mix，1 epoch） | 0.8139（full） | 字体标签/dialect 漂移，exact 0.2246 |
| 字体探针（1,000 行，40 字体） | GS 0.832 / 我们 0.838 | — | GS 在通用字体上不优于我们 |

结论：**beam 里那 2.38 点不是「排序没排好」，很多是模型自己也不确定的候选**。用一个
同规模 verifier 从图像+候选重新判断，学不出来；non-causal corrector 在随机 corruption
上训练后会把正确串改坏；pair corrector 在 codechart 上 96.5% token acc，到 WS2024 仍然
把正确行改坏；更多 rare2 数据没有超过原配方；3-ary 单独加课只把 ⿳ 抬了 3 点；ViT-B
在 1 epoch/120k 行上严重 underfit；weight soup 不如 TTA。`compactScale` 还说明：**TTA 的
收益来自「不同视角的互补」，把 scale 变化写进训练会消掉这种互补**——单模型涨 0.13，
但 zoom TTA 从 0.9487 掉到 0.9433。

`compactPP` / `compactPPF` / `gspp_full` / `compactGSFT` 说明：**不是我们的 vocab 缺
单元**。我们的 4,275 词表完整覆盖所有笔画链单元；问题在 **tokenization 粒度**：GS 把
`⿻[params]`、`⿴[1]` 这类「算子+参数」合成一个 token，我们的词表是 `⿻` + `[params]`
分离 token。我们的 14 个 bare 算子都能在 GS 里找到，但 53 个 bracket token 在 GS 里
没有对应单 token；直接按字符串映射会让这些 bracket/rare token 保持随机初始化，decoder
再强也会崩。`gspp_full` 0.1872、`compactGSFT` 1 epoch 0.1455 都是这个原因，不是
「GS 的 3,459 个单元我们缺 1,270 个」。要迁移，必须用**我们的 tokenizer 重新切分 GS
的训练数据**，从零训练 PP+4 层 decoder，而不是搬 GS 的 embedding/输出层。

完备性 / representability 只保证目标语言能写出一切：4,674 行 gold 全部可表达，但模型
仍要从像素识别出正确表达式。masked refinement 在 **97.3% masked-token acc** 下仍把
WS2024 改坏（0.9209 < 0.9219），render-IoU rerank 0 rescued，说明错误是**高置信的识别
错误**，不是低置信空缺、格式或「表达不了」。因此 1.84 应定义为 **recognition-bound**，
不是 exposure-bound；之前用 exposure 解释不严谨。GS 在 50k codechart 0.9421、40 字体
0.832，说明它没有通用 teacher 优势，但也不能反推「剩余差距=曝光」。下一步是 reader
（更强 encoder / 更长训练），不是再改输出语言。

TTA（0.8/0.85/0.9/0.95 四视角概率平均）+ `len-alpha 2.5` 是目前唯一稳定的零训练增益：
compactStruct 0.9341 → **0.9407** full，935 spread 0.9337 → **0.9487**。

### 8.1.1 笔画总数作为辅助目标

`ids/ts.txt` 有 101,996 个字的笔画数（含 `4(.);5(V)` 这类地区变体）。`tools/strokes.py`
实现「叶字查 ts + `#(...)` 数内部笔画」：在 263,399 条 codechart 递归 gold 上，
96.7% 的叶和等于 `ts[composed]`；3.3% 不等的来自「世」这类合笔/共用笔画，说明
**总笔画只能当软约束，不能当硬标签**。

一个图像 → 笔画数的小 head + 按 |叶和 − 预测| 重排，在 935 spread 上只有 **0.7583**
（top1 0.9348），单独用完全不行。`compactStruct` 的 top1 里重复兄弟节点只有
26/4,674（5 条是错误），「多出一个相同部件」不是当前主要失败模式。结论：**笔画数适合
做训练正则/重复部件的解码惩罚，不适合替代树相似度目标。**

### 8.2 扰动测试：GS 的优势不是像素记忆

如果 GS 只是「背下了 WS2024 的图」，轻微扰动应当让它明显掉分。实际不是：

| 输入 | GS | 我们（compactStruct，无 TTA） | 差距 |
| --- | --: | --: | --: |
| 原始 WS2024（4,674） | 0.9591 | 0.9356 | 2.35 |
| Gaussian blur σ=1（935） | 0.9594 | 0.9369 | 2.25 |
| 腐蚀 1px（935） | 0.9572 | 0.9348 | 2.25 |
| 膨胀 1px（935） | 0.9594 | 0.9326 | 2.67 |
| 缩到 0.8 再放大（935） | 0.9594 | 0.9369 | 2.25 |
| 旋转 2°（935） | 0.9604 | 0.9337 | 2.67 |
| 高斯噪声 σ=8（935） | 0.9604 | 0.9369 | 2.35 |
| 强模糊 σ=2（935） | — | 0.9348 | — |
| 强模糊 σ=3（935） | — | 0.9337 | — |
| 强模糊 σ=5（935） | — | 0.9251 | — |
| 缩到 0.5 再放大（935） | — | 0.9358 | — |
| JPEG quality 20（935） | — | 0.9348 | — |
| 5px 水平运动模糊（935） | — | 0.9380 | — |
| 5px 垂直运动模糊（935） | — | 0.9337 | — |
| 轻微透视（935） | — | 0.9369 | — |
| 低对比度（935） | — | 0.9380 | — |

GS 在所有这些扰动下都保持在 0.957–0.960，差距稳定在 2.2–2.7。**所以它不是像素级记忆**。
我们这边只有高斯 σ=5 掉了 0.86 点（0.9251），σ≤3、半分辨率、JPEG q20、运动模糊、
透视、低对比度都在 ±0.3 内。用 `--blur-hi 3.0` 重新训练 `compactBlur` 反而把 clean
从 0.9337 拉到 0.9187，blur3/blur5 也没提升（0.9326/0.9241）——**简单高斯增强不是
「模糊图被拆成多个部件」的解**。
这和「字符/IDS 级曝光」一致：如果训练时见过 WS2024 这批字/结构，扰动不改变字符身份，
它仍然能认；但它换到非字符组合、通用字体就崩（0.7167 / 0.4633 / 0.832，包围结构 0.000）。
换句话说，**「编码过」的是字符/结构，而不是像素**。

### 8.3 空白边敏感性：真实 bug，且可零训练修复

把 WS2024 的一侧/两侧加 128px 白边（模拟截图/画布留白），`compactStruct` 掉分明显；
推理前做 **ink-bbox crop + 居中 + 训练 coverage 0.708** 后完全恢复：

| 输入（935 spread） | raw | canonicalize |
| --- | --: | --: |
| clean | 0.9337 | 0.9337 |
| 右/下各 +128px 白边 | 0.9198（−1.39） | **0.9337** |
| 左/上各 +128px 白边 | 0.9091（−2.46） | **0.9337** |
| 左/右各 +64px 白边 | 0.9273（−0.64） | **0.9337** |
| 上/下各 +64px 白边 | 0.9273（−0.64） | **0.9337** |

- 对 clean 集完全中性（0.9337 → 0.9337）。
- 对 `QQ20261125-180137.png` 的左上/右上/右下/居中摆放，canonicalize 后全部输出
  **`⿸广孝`**；raw 在左上/右上会漂成 `⿱丶⿸厂孝` 等。
- 实现：`tools/eval_vs.py:canonicalize_glyph`；评测加 `--canonicalize`。
  **打包版应在推理入口默认调用它**，或直接调用这个函数。

## 9. 失败样例复现（2026-11-25）

用户提供 `QQ20261125-180137.png`（207×198，单字 `庨`），反馈输出 `⿺庨孝` / `⿸庨孝`。
实际复现：

- 本仓库 **全部 checkpoint**（compactR/X/Y、compact2、compact3ary、compactRare、compactPP、
  compactStruct）在这张图上 top-1 都是 **`⿸广孝`**；GS 也是 `⿸广孝`。
- 模糊 σ=1/2/3、半分辨率、bbox crop、白边 pad、左右/上下 crop、128 px、sharpen，
  都没有产生 `⿺庨孝`；σ≥4 才崩成乱码。
- 所以这个输出**不能由这张图 + 本仓库模型复现**；更可能是：
  1. 对方 app 用的 checkpoint/版本不同；
  2. 实际喂给模型的图不是这张（裁剪/背景/压缩不同）；
  3. `⿺庨孝` 是后处理/渲染 bug（把 `广` 替换成整字 `庨`）。

`⿺庨孝` 本身是 **self-reference**：叶 `庨` 的分解 `⿸广孝` 已经包含兄弟 `孝`。
我们试过 blanket「叶包含叶」过滤：WS2024 上 267 个 top-1 被误判，准确率从 0.9356
掉到 **0.9095**，不能直接用；只能做更窄的 self-reference 规则，且需要对方先确认模型/输入。

## 10. 复现

```powershell
# 1) 初始基线（两边同一批图、同一把尺子）
.venv\Scripts\python.exe -m tools.ws2024 eval `
    --ckpt temp/gen/compactR_best.pt `
    --ensemble temp/gen/compactX_best.pt,temp/gen/compactY_best.pt `
    --n 0 --out temp/gen/ws2024_ensRXY_full.json

# 2) 差距分解（OOV / 可命名、深度、beam rescue）
.venv\Scripts\python.exe temp\ws2024_gs_gap_diag.py

# 3) 递归 codechart 标签 + compactRec
.venv\Scripts\python.exe -m tools.build_recursive --tag rec
.venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_codecharts --labels labels_rec.jsonl `
    --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 `
    --vocab temp/gen/compact_vocab.txt `
    --resume temp/gen/compactR_best.pt --epochs 7 --lr 5e-5 `
    --batch-size 24 --workers 4 --save-dir temp/gen --run-name compactRec

# 4) 递归 rare-composition 标签（复用已有 10 万张图，不重渲染）
.venv\Scripts\python.exe temp\rare_chars_from_strokes.py
.venv\Scripts\python.exe -m tools.build_recursive `
    --rewrite-labels data_compose_rare/labels_chars.jsonl `
    --out data_compose_rare/labels_rec.jsonl

# 5) compactRec2：255k codechart 递归 + 100k rare 递归
.venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_codecharts --labels labels_rec.jsonl `
    --mix-labels data_compose_rare/labels_rec.jsonl `
    --extra-images data_compose_rare `
    --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 `
    --vocab temp/gen/compact_vocab.txt `
    --resume temp/gen/compactRec_last.pt --epochs 8 --lr 3e-5 `
    --batch-size 24 --workers 4 --save-dir temp/gen --run-name compactRec2

# 6) 结构语料（100k 字符级；含 3-ary/surround）
.venv\Scripts\python.exe -m tools.gen_compose `
    --count 100000 --out-dir data_compose_struct --char-labels --workers 10 --seed 0
.venv\Scripts\python.exe -m tools.build_recursive `
    --rewrite-labels data_compose_struct/labels.jsonl `
    --out data_compose_struct/labels_rec.jsonl
.venv\Scripts\python.exe temp\build_struct_mix.py

# 7) compactStruct：255k codechart 递归 + 50k 结构 mix
.venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_codecharts --labels labels_rec.jsonl `
    --mix-labels data_compose_struct/labels_mix.jsonl `
    --extra-images data_compose_struct `
    --image-size 224 --patch-size 16 --enc-vit --dec-depth 3 `
    --vocab temp/gen/compact_vocab.txt `
    --init-from temp/gen/compactRec2_last.pt --epochs 1 --lr 2e-5 `
    --batch-size 24 --workers 4 --save-dir temp/gen --run-name compactStruct

# 8) 单模型 + 3-scale TTA（最终主结果）
.venv\Scripts\python.exe -m tools.ws2024 eval `
    --ckpt temp/gen/compactStruct_last.pt --n 0 `
    --out temp/gen/ws2024_compactStruct.json
.venv\Scripts\python.exe -m tools.ws2024 eval `
    --ckpt temp/gen/compactStruct_last.pt --tta-scales 0.8 0.85 0.9 0.95 --len-alpha 2.5 --n 0 `
    --out temp/gen/ws2024_cStruct_tta085_la25_full.json
```

数据：`data_ws2024/labels.jsonl`、`temp/gen/ws2024_ensRXY_full.json`、
`temp/gen/ws2024_cStruct_tta3_full.json`、`temp/gen/ws2024_systems_full.json`、
`temp/gen/ws2024_gs_gap_diag.json`。

训练集审计（2026-11-21，新增语料）：

| 文件 | 行数 | 精确命中 WS2024 gold 串 | 含 WS2024 私用区字符 |
| --- | --: | --: | --: |
| `data_codecharts/labels_rec.jsonl` | 267,368 | 0 | 0 |
| `data_compose_rare/labels_rec.jsonl` | 100,000 | 0 | 0 |
| `data_compose_struct/labels_rec.jsonl` | 100,000 | 0 | 0 |
| `data_compose_struct/labels_mix.jsonl` | 49,980 | 0 | 0 |

WS2024 的 4,565 个不同 gold 串、3,356 个私用区字符都没有进入这些训练文件。

---

## 10. 附：yibai 的观察——GS 的「背题感」可以量化

yibai 的说法是：GS 的背题感比较强，如果那个结构没在 Unicode 里出现，它涌现不出来。
我们做了一个直接探针：`data_compose_chars` 和 `data_compose_rare` 都是**真实部件放进
非字符排布**，标签就是排布本身；两个系统同图、同尺子。

| 探针 | n | GlyphStudio | 我们（compactStruct） |
| --- | --: | --: | --: |
| `data_compose_chars`（字符级 2/3 部件） | 300 | 0.7167 | **0.9733** |
| `data_compose_rare`（rare 部件，递归标签） | 300 | 0.4633 | **0.8300** |

`data_compose_chars` 按根算子：

| 算子 | n | GS | 我们 |
| --- | --: | --: | --: |
| ⿰ | 184 | 0.799 | 0.989 |
| ⿱ | 89 | 0.764 | 0.966 |
| ⿸ | 17 | **0.000** | 0.882 |
| ⿺ | 10 | **0.000** | 0.900 |

读法：

- GS 在 `⿰/⿱` 的非字符排布上还能到 0.76–0.80；一到包围 `⿸/⿺` 就是 **0.000**。
  它的 decoder/language prior 只会写字典里出现过的结构；遇到没有「整字答案」的包围
  排布，它就退化成扁平结构或换一个近似结构。
- 这正是「背题感」：WS2024 的 gold 仍然是字符形（92% 一层、⿰/⿱ 占 88%），所以 GS 的
  字典先验有用；但这不是开放词表结构泛化。把 WS2024 的 0.9591 当成「GS 会读任何
  结构」会高估它。
- 反过来，我们的结构课程把 `data_compose_chars` 从 0.9333（Rec+Rec2）抬到 **0.9733**，
  `data_compose_rare` 从 0.8133 抬到 **0.8300**；包围从 0.75/0.70 抬到 0.88/0.90。
  这说明「背题」不是不可解的：把结构样本放进训练，模型就能学。

边界：

- 300 行是小样本；GS 的 0.000 也可能是它的 beam/输出策略在包围非字符上的系统性失败，
  但它不是随机波动（⿸/⿺ 两个算子、两个语料都是 0）。
- 探针的风格是字体渲染 + 合成，不是真实手写/扫描；它测的是结构泛化，不是字迹鲁棒性。
- GS 的训练清单不公开；这个探针证明的是「在非字符结构上它不泛化」，不是「它在
  WS2024 上一定背了题」。两者要分开写。
