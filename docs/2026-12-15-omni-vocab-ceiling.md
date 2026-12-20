# Omni 的单字低分是不是「vocab 没细到笔画链」？——不是，离它的方言上限还差得远（2026-12-15）

日期：2026-12-15
对象：`OpenGlyph/OpenGlyph-Omni`（本地 `temp/openglyph_omni/`）
前作：[`docs/2026-12-11-openglyph-omni-eval.md`](./2026-12-11-openglyph-omni-eval.md)
本文数字可用 §6 的命令复现；逐行探针输出在 `temp/omni_vocab_probe.json`。

## 0. 一页结论

1. **「没有笔画链」这件事是真的**：Omni 的 IDS 输出层只有 14 个记号
   （`<ids>`、`</ids>` + 12 个标准 IDC 算子 `⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻`），
   **没有 `#(...)` 笔画程序、没有 `[...]` 参数化算子、没有变体后缀**；叶子是字符
   （Unicode 码位范围写死在 `protocol.py` 的 `LEAVES` 里）。
2. **但它被评的那个 benchmark 的 gold 本身就是字符级**。Hanzihai 16k 的 unencoded
   9,319 行里 8,438 行（**90.55%**）的金标可以直接用 Omni 的方言写出来；旧报告用的那
   200 行里是 **160/200 = 0.80**。**所以它的方言上限至少是 0.80，不是 0.29。**
3. **重跑它自己的 speller 接口**（前 200 unencoded，`encode_page` → `decode_roi` beam 3）：
   top-1 **0.17（34/200）**。旧报告的 0.29（58/200）没能复现（脚本没留，可能样本/协议不同），
   但无论哪个数，都只有方言上限的 21%（34/160）到 36%（58/160）。
4. **叶子词表也不缺**：从 `speller_long20k.safetensors` 的 PartRows 还原出
   **15,317 个不同部件字**，覆盖这 200 行 gold 的 **478/478 个叶子**（全量 unencoded 为
   99.3%）。挡住的是结构层，不是叶子层。
5. **结论：低分不是「vocab 没到笔画链」造成的。** 缺笔画链只把天花板压到 0.80（这个
   benchmark）/ 0.7551（Ext J，字符级写手的等价上限），而模型离天花板还有 3–4 倍的差距。
   余下的差距要么是识别/拼写错误，要么是输入分布（208 px 页面 ROI 裁剪 vs 128 px 单字
   代码表裁剪）。
6. **跨数据集的覆盖（§7）**：char 级 gold 的数据集它都能写出 90–100%（汉字海 93.3% /
   unencoded 90.6%、WS2024 99.1%、Novel-IDS 100%）；只有 Ext J 是字符级写手写不出的，
   直接可写 17.0%、等价上限 75.51%。叶子词表（PartRows 15,317 个部件）对各数据集的
   gold 叶子覆盖 98.8–100%。

---

## 1. Omni 的输出语言（从发布包读出来的）

| 项 | 值 | 来源 |
| --- | --- | --- |
| 总词表 | **407,143** | base 248,077 + 159,052 + 14 |
| IDS 层记号 | **14**：`<ids>`, `</ids>`, 12 个标准 IDC | `ids-tables.json` |
| 笔画程序 | **0 个**（159,052 个新增 token 里没有任何含 `#` / `#(` / `[` 的） | `tokens.json` 实查 |
| 参数化算子 | **0 个** | 同上 |
| 叶子 | 单字符，限 `LEAVES` 四个码位段：4E00–9FFF、3400–4DBF、20000–3347F、2E80–2EFF、31C0–31E5 | `protocol.py:42` |
| 语法 | 12 算子任意嵌套 + 叶子（可逐字节拼，故叶子不受 BPE 切分限制） | `protocol.py` Vocab/Constraint |

对照 Ext J 的 gold（82.66% 的行含 `#(...)`）：字符级写手的天花板是 0.7551
（字典 lv1 路径等价率，见 `docs/2026-11-16-image-to-ids-survey.md` §4.1）。
所以 Omni 在 **Ext J** 上 `vs_ids` 的硬上限就是 **0.7551**——它若被拉去跑 Ext J，
这是应该先写清楚的数。

## 2. 在 Hanzihai unencoded 上，方言上限是多少

判据（`temp/omni_vocab_probe.py` 的 `writable()`）：gold 能解析，所有算子都是那 12 个、
无 `[param]`、无 `#(...)`、叶子是单字符且在 `LEAVES` 段内、无后缀。
满足 ⇒ 一个完美的 Omni 可以直接写出 gold ⇒ 这是**下界**（还没算 Normalizer 的等价路径）。

| 子集 | n | 可直接写成 | 被什么挡住 |
| --- | --: | --: | --- |
| Hanzihai unencoded 前 200 | 200 | **160（0.8000）** | primitive 20、非标准算子 7、参数化 5、叶子越界 8（互斥，合计 40） |
| Hanzihai unencoded 全量 | 9,319 | **8,438（0.9055）** | primitive 273、叶子越界 286、参数化 215、非标准算子 106、解析失败 1 |
| Hanzihai 全部 | 15,999 | **14,929（0.9331）** | — |
| Ext J 全量（对照） | 4,405 | **748（0.1698）** | primitive 3,641、参数化 400、非标准算子 132；但等价上限 0.7551 |

被挡住的例子（前 200）：
- primitive：`⿸#(-一𠄌)丨`；
- 非标准算子：`⿼工一`（⿼、⿽ 不在 12 个里）；
- 参数化：`⿻[,,r,]㇂⿱二㇇`（`⿻[1:-1]` 等）；
- 叶子越界：`〢`（U+3022，不是 CJK 统一表意/部首/笔画段）、`コ`、`ユ`。

**读法**：在这 200 行上，一个「只会写字符级 IDS」的完美模型可以拿 0.80。
所以 0.29（或本文测到的 0.17）里至少一半以上的差距不是方言。

## 3. 实际 vs 上限（重跑探针）

协议照旧报告 §3.2：每张单字 crop 先 `encode_page` 得到 canonical 图，再对全图 ROI 调
`decode_roi(beam_size=3)`；输出 `<ids>` / `<gw>` / 单字统一转回 IDS，用
`Normalizer(load_rules("ids/ids_lv0.txt"), ignore_suffix=True)` 与 gold 比。

| 量 | 值 |
| --- | ---: |
| top-1（200 行） | **0.1700（34/200）** |
| 其中：方言可写行（160） | **34/160 = 0.2125** |
| 其中：方言挡住行（40） | **0/40** |
| 旧报告的同协议数字 | 0.29（58/200）——本文没复现，原因不明（样本未记录） |
| 方言上限（可直接写） | 0.80 |

输出侧的旁证（200 条）：
- **0 条含 `#(`，0 条含 `[`，0 条输出单个字符**——语法强制，全部是字符级 IDS；
- 平均长度 **3.29** 字符（gold 平均 4.83），其中 `⿱` 开头 118 条、`⿻` 32、`⿹` 21、
  `⿰` 8——它偏好写一个浅层的两部件分解；
- 33 条 exact、1 条靠等价算对（34 条命中）；错误例子：
  gold `𰀁` → `⿱十十`，gold `⿻乚二` → `⿱土七`，gold `⿱⿺㇉一一` → `⿱匕一`，
  gold `⿱丅𠃌` → `⿱工𠃌`。

这些错误全都是「部件/结构读错」，不是「用错了方言」——它写出来的东西本来就是参考的
那一层。

## 4. 叶子词表（PartRows）也不缺

`speller_long20k.safetensors` 的 `ids_parts.*` 有 17,004 行。按 `protocol.PartRowsPT`
的 (前缀字节, 下一个 token) 边表把整棵 trie 走一遍，得到 **15,317 个不同部件字**；
这 200 行 gold 用到的 478 个叶子全部在表里（100%），全量 unencoded 的 28,903 次叶子
出现有 99.3% 在表里。**它写不出某个部件的可能性，在叶子层基本不存在。**

（需要说明：PartRows 只是给 logits 加校正，不限制字母表；真正的限制是语法的
`LEAVES` 码位段和 12 个算子。）

## 5. 那它差在哪（假设，未逐条消融）

1. **输入分布**：speller 的训练输入是 208 px 页面 ROI 裁剪（有页面上下文/邻字），
   我们喂的是 128 px 的孤立代码表单字；`encode_page` 的自动 canonical 对单字也不一定
   走同一条路。
2. **任务接口**：它的主阅读器任务是把整页写成文字，遇到无码位的字才「开口」写 `<ids>`；
   单字强制走 speller 是改造用法，不是它的原生分布。
3. **浅层输出偏好**：平均 3.29 字符、`⿱` 占 59%——即使可写（gold 有更深/别轴的结构），
   它也更常写一个短的两部件近似。
4. **识别本身**：错误例子里两部分常常都是「形近部件」，是认字错误不是语法错误。

要证实这些需要在页面上（行/页上下文）重评，而不是再往单字上想办法。

## 6. 复现

```powershell
# 方言上限 + 探针（200 行，RTX 4060 Ti bf16，约 6 分钟）
.venv\Scripts\python.exe temp\omni_vocab_probe.py --n 200 --out temp\omni_vocab_probe.json

# 只看上限（不加载模型）：
#   见 §2 的 writable() 判据，脚本里 writable() 即此实现
```

相关文件：`temp/omni_vocab_probe.py`（探针）、`temp/omni_vocab_probe.json`
（逐行 raw/pred/gold/hit/writable）、`temp/omni_vocab_probe.json`、`temp/openglyph_omni_parts.json`（15,317 部件表）。

## 8. 按 vocab 算的「理论上限」（完美解码器能到多少）

判据：一行**算可达**，当且仅当存在某个 Omni 的 vocab 与语法能产出的输出字符串，使它在
该数据集的 `Normalizer` 下判对。三条路（并集）：

1. **direct**：gold 串本身可写（上一节 §7 的数）；
2. **char**：该行的 Unicode 字本身能输出、且与 gold 等价（`Normalizer.same(char, gold)`）——
   对 Ext J 这是 4,296/4,405 行，因为 `Normalizer.with_labels` 把每个 Ext J 字的标注分解
   加进了规则表；
3. **form**：gold 的某个规范形可以从允许的字符叶 + 12 个算子构造出来（逐行验证过：
   构造出该串再 `norm.same(pred, gold)`）。

| 数据集 | n | direct | + char | + form | **vocab 上限（并集）** | 不可达/不可判定 |
| --- | --: | --: | --: | --: | --: | --: |
| Ext J 4,405 | 4,405 | 0.1698 | 0.9753 | 0.7442 | **0.9936** | 28 不可达（其中 34 行的规范形不可判定） |
| 汉字海 16k 全部 | 15,999 | 0.9331 | 0.4045 | 0.8406 | **0.9556** | 710 不可达 |
| 汉字海 unencoded | 9,319 | 0.9055 | 0.0000 | 0.8293 | **0.9270** | 680 不可达 |
| IRG WS2024 | 4,674 | 0.9914 | 0.0000 | 0.7640 | **0.9934** | 31 不可达 |
| Novel-IDS | 13,483 | 1.0000 | 0.0000 | 0.4258 | **1.0000** | 0 |

**关键发现：Ext J 的 vocab 上限不是 0.7551，而是 0.9936。** 0.7551 是「词典字母表里
没有 Ext J 字本身」的字符级写手（GlyphStudio、han2ids）的上限——它们只能写字典给出的
分解。Omni 的词表包含**全部 4,298 个 Ext J 字**（`extension_characters` 里 4,298/4,298，
字节级 BPE 也能拼任意字符），它可以直接输出这个字本身；而我们的 `Normalizer.with_labels`
把每个字的标注分解当作等价形式，所以「输出字本身」就算 `vs_ids` 对——这就是 0.9753 的来源。
再叠上可直接写的 748 行和可构造规范形的 3,278 行，并集 0.9936。

同样地，汉字海 encoded 行有 40.45% 可以靠「直接输出该字」判对；unencoded 没有字，只能
靠写 IDS，上限 0.9270。

**所以按 vocab 算，Omni 在这几个数据集上的上限是 92.7%–100%**，它实际拿到的
0.17（汉字海 unencoded 探针）离上限还差 5 倍以上。这再次说明它不是被 vocab 卡住的。

复现：

```powershell
.venv\Scripts\python.exe temp\omni_vocab_ceiling.py --norm extj     --labels data_codecharts/labels_extj.jsonl --char-field composed
.venv\Scripts\python.exe temp\omni_vocab_ceiling.py --norm hanzihai --labels temp/hanzihai_16k/labels.jsonl --char-hex code
.venv\Scripts\python.exe temp\omni_vocab_ceiling.py --norm hanzihai --labels temp/hanzihai_16k/labels.jsonl --char-hex code --require-empty code
.venv\Scripts\python.exe temp\omni_vocab_ceiling.py --norm ws2024   --labels data_ws2024/labels.jsonl --char-hex cp
.venv\Scripts\python.exe temp\omni_vocab_ceiling.py --norm novel    --labels temp/novel_ids/labels.jsonl
```

脚本：`temp/omni_vocab_ceiling.py`（上限）、`temp/omni_token_ceiling.py`（早期版本，仅 form+direct）。

## 7. 它在各数据集上到底能写出多少 gold

「能描写」分两层：

- **叶子层**：语法的 `LEAVES` 码位段几乎覆盖所有汉字/部首/笔画；`PartRows`（15,317 个
  不同部件字）对各数据集 gold 叶子的覆盖如下表。**叶子不缺**。
- **结构层**：只有 12 个标准算子、无 `#(...)`、无 `[...]`、无变体后缀。这决定了下表的
  「可直接写出」列。

| 数据集 | n | 可直接写出 gold | 被什么挡住（行数互斥） | gold 叶子被 PartRows 覆盖 |
| --- | --: | --: | --- | --: |
| 汉字海 16k（全部） | 15,999 | **93.31%** | primitive 354、叶子越界 343、参数化 230、非标准算子 135、解析 8 | 99.51% |
| 汉字海 unencoded | 9,319 | **90.55%** | primitive 258、叶子越界 298、参数化 212、非标准算子 112 | 99.33% |
| IRG WS2024 | 4,674 | **99.14%** | 叶子越界 11、参数化 11、非标准算子 12、primitive 6 | 98.78% |
| Novel-IDS（13,483 张） | 13,483 | **100.00%** | — | 99.82% |
| Ext J 4,405 | 4,405 | **16.98%** | primitive 3,129、参数化 396、非标准算子 132 | 100.00% |

读法：

- **字符级 gold 的数据集（汉字海、WS2024、Novel-IDS）它几乎都能写**：90–100%。所以这些
  数据集上的低分不可能用「vocab 不能描写 gold」解释。
- **只有 Ext J 是真被结构挡住的**：直接可写只有 17.0%，但字符级写手的等价上限是
  **75.51%**（字典 lv1 路径与笔画级 gold 等价的比例）。也就是说，Omni 在 Ext J 上的
  `vs_ids` 天花板是 0.7551——要报 Ext J 的 Omni 成绩，必须先写这句。
- 训练语料 `data_codecharts/labels.jsonl`（269,219 行）里 265,863 行用**变体后缀**
  （`木d` 这类）：字符串上不能原样写出，但在我们的 `ignore_suffix=True` 归一化下等价，
  所以按评测尺子不算挡住。
- 挡住字符级 gold 的那些行（~1–9%）也只是少量：非标准算子 `⿼`/`⿽`、参数化 `⿻[...]`、
  少数越界叶子（`〢`、`コ`、`ユ`），以及 `#(...)` 笔画程序。
