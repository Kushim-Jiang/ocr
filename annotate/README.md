# 缺结构 · IDS 标注（按组）

给站点「缺结构」页里没有 `ids` 的记录逐字标 IDS。本地工具，不动线上数据：标注结果落在
`annotate/data/annotations.ndjson`，可导出 TSV。

**当前这一期：W 组无 ids**（`build_items.py --source nostructure --groups W`）。第一批 480 条
（`WC` 前 480 号）已标完：477 条补进数据、3 条结构不完整（`WC021D` / `WC02BC` / `WC0315`）退回重标；
补齐后缺结构 W 从 20,775 降到 **20,298**，去重字形后这一期清单 **19,667 条**（164 页）。
**两个模型都跑**：逐字一致 10,931/20,144（上一版清单）、这一版清单 lv1 一致 **13,186**（仅 lv1 2,483）。
清单变了以后不用重跑模型——同 ziid 的 top-5 直接从上一期 `predictions.json` 里接着用
（`_scratch/carry_w_preds.py`），只补跑真正新增的。

上一期 Z 组：清单 8,488 条，先标了 48 条（已补进数据、2 条挂 U，`todo` #39），其余仍缺；
再往前是「带通配符 ids」（#36）、T+P 286 条（#34）、N 组 149 条（#31）。
各期归档在 `annotate/data/archive/<期>_<日期>*/`。

两个模型各给 top-5：

| 列 | 模型 | 说明 |
| --- | --- | --- |
| 咱的模型 | `temp/gen/compactStruct_best.pt` | 字符级 compact 方言，结构课程微调；IRG WS2024 全量 `vs_char` **0.9341**（当前最好的单模型之一） |
| GlyphStudio | `temp/gs/models/ids/model.pt` + `ensemble_1.pt` | GlyphStudio 自己的 `inference_config.json` 指定的双模型 ensemble，字符级递归方言 |

**两模型 top-1 完全一致**时，输入框默认填入该串（仍可改、可点别的候选）。
**写法不同、但折成 lv1/lv2 后相同**也算一致（见下节），同样自动预填。

## lv1 / lv2：两个模型的「不一样」常常是同一个字

ids.zi.tools 对一条 IDS 会给出三层（`ids012`）：

| 层 | 含义 | 例 |
| --- | --- | --- |
| lv0 | 原串，只是给结构符后的部件点上了分隔点 | `⿰亻⿱屮.虫` |
| lv1 | 把子结构折成整字 | `⿰亻𧈪` |
| lv2 | 整条再折成一个字（本身就是字时） | `𠋷` |

所以 `⿰亻⿱屮虫`（GlyphStudio）和 `⿰亻𧈪`（我们）其实是同一个字，逐字比会白算成「不一致」。
`annotate/lv_cache.py` 把页面会用到的所有串（预测 + 已标注）预先查好存成
`data/lv_cache.json`；服务端按 lv1/lv2 判一致、算「默认提案」，候选右侧会把与原文不同的
`lv1` / `lv2` 标出来；左侧「仅 lv1 一致」筛选专门看这类「写法不同其实是同一个字」的条目，
方便决定要不要留更细的分解。

T+P 这一期：逐字一致 190/286，折成 lv1 后一致 **250/286**（多出 60），仍不一致 36。

## 用法

```powershell
cd D:\Github\ocr
$env:PYTHONIOENCODING = 'utf-8'

# 1. 取清单（可多组），裁 sprites_<组> 雪碧图为单字图
.\.venv\Scripts\python.exe annotate\build_items.py                       # 缺结构，默认 T,P
.\.venv\Scripts\python.exe annotate\build_items.py --groups Z            # Z 组（字形走 open-data 书影）
.\.venv\Scripts\python.exe annotate\build_items.py --source wildcard     # 带 ？/⬚ 的 ids
.\.venv\Scripts\python.exe annotate\build_items.py --source wildcard --groups U

# 2. 两个模型各跑一遍（GPU，几百条约几分钟），缓存 top-5
.\.venv\Scripts\python.exe annotate\predict.py          # 加 --no-gs / --no-ours 只跑一边
.\.venv\Scripts\python.exe annotate\predict.py --no-gs  # 单模型（W 这批就是）
.\.venv\Scripts\python.exe annotate\predict.py --limit 10 --out annotate\data\predictions_test.json

# 2b. 把候选折成 lv1/lv2（ids.zi.tools，批量 100，结果进 data/lv_cache.json）
.\.venv\Scripts\python.exe annotate\lv_cache.py            # 加 --offline 只报缺口
.\.venv\Scripts\python.exe annotate\lv_cache.py --top-only # 大清单只查两边 top-1

# 3. 用本机字体裁出 IDS 文本需要的 WOFF 子集（生僻字，避免豆腐块）
.\.venv\Scripts\python.exe annotate\build_fonts.py

# 4. 起本地标注页
.\.venv\Scripts\python.exe annotate\server.py            # http://127.0.0.1:8765
```

`build_items.py` 直接调用 `yedict-site` 的 `backend.database._nostructure_lists()`（`--source
nostructure`，缺结构清单与站点 `/nostructure` 完全同源，含 goto / W 链规则）；`--source wildcard`
则扫数据仓库 `char/*.ndjson` 找 ids 含 `？`/`?`/`⬚` 的真记录（`redirect`/`books/zihai` 的 `t`/
`cns` 的 `uz` 这些汇入壳不算）。字形按组从 `sprites_<组>/manifest.ndjson` 取（N→`sprites_n`、
T→`sprites_t`、U→`sprites_u` 优先、兜底 `sprites_kx`…）。默认路径可用 `--site` / `--data` / `--out` 覆盖。

它还会写 `data/project.json`（`groups` / `label` / `mark` / `counts`），标注页的标题、
左侧角标、「已标注 x / y」和导出文件名都跟着这个文件走，换组只改 `--groups`。

`build_fonts.py` 只读本机已装的 SimSun / SimSun-ExtB / SimSun-ExtG / 微软雅黑（以及
scratch 里的 TH-Tshyn），按字裁成几个小 WOFF 子集和 `data/fonts/fonts.css`；
不往仓库里放字体文件。换机器或换清单后重跑一次即可。

## 页面

- 左栏：进度、筛选（全部 / 未标注 / 已标注 / 两模型一致 / 仅 lv1 一致）、**组别筛选**（清单跨组时出现）、
  保存后自动跳下一条（跨页也会跳）、导出 TSV、结构符号图例。
- 主区**分页**（每页 120 张）：大清单（Z 组 8,488 条）一次渲染会卡，所以只渲染当前页；
  底部有上一页 / 下一页 / 跳页输入，右上角显示「第 x / y 页 · 本页 a–b · 共 n 条」。
- 每张卡：字形 + ZIID（带组别角标）+ 码位（U/N 给 `U+xxxxx`、T 给 `CNS 面-行-字`、
  P 给旧站私有编码、W 给块+行号、Z 给字海页码+位次）+ 部首/笔画；两列各 5 个候选按钮；
  输入框 + 保存 / 清除 / 下一条。
- **单模型批次**（`--no-gs`）：GlyphStudio 那列显示「这批没用 GlyphStudio」，
  top-1 直接预填成提案，徽标写「单模型」，「两模型一致 / 仅 lv1 一致」两个筛选自动隐藏。
- **有「现有 ids」的条目**（带通配符那批）：卡片中部显示现有 ids，通配符 `⬚`/`？` 标成橙色；
  点「填入」把现有串放进输入框，改掉通配符再保存。
- 输入框回车保存。
- 已保存的行会变绿边并显示来源（两模型一致 / 咱的模型 / GlyphStudio / 手动填写）。
- IDS 里的结构符（⿰⿱⿸…）用蓝/紫显示；它们在 Unicode 里本来就是虚线框示意图，不是缺字。

## 标注存储

`annotate/data/annotations.ndjson`，一行一条：

```json
{"ziid":"T36248","ids":"⿰亻𧈪","lv1":"⿰亻𧈪","source":"both","ours_top1":"⿰亻𧈪","gs_top1":"⿰亻⿱屮虫","saved_at":"2026-11-23T16:30:00+08:00"}
```

`source` 由服务端按保存时的候选现算（「这串出现在哪个模型的候选里」，any rank；原串或
lv1/lv2 相等都算），前端传的不算数；`lv1` 是保存串的 lv1 写法（补数据时直接能用）。
保存时用 `idsparser.parse_expr` 做一次语法检查：不过只返回 `warning`，仍然保存
（标注者的判断优先）。导出 `/api/export.tsv` 带 UTF-8 BOM，列是
`ziid / ids / lv1 / source / ours_top1 / gs_top1 / saved_at`，文件名按 `project.groups`
（如 `tp_ids_annotations_20261123.tsv`），Excel 直接打开不乱码。

## 数据/模型更新后

- 缺结构清单变了（又补过 ids、新合并等）：重跑 `build_items.py` + `predict.py`；
  已有的 `annotations.ndjson` 不会丢，`/api/items` 会把旧标注并回来。
- 换组：`build_items.py --groups ...`，并把上一期的 `items/predictions/annotations`
  挪进 `data/archive/<组>_<日期>/`，免得两期的标注混在一个 `annotations.ndjson` 里。
- 换模型：`predict.py --ours-ckpt temp/gen/xxx.pt`；GlyphStudio 用 `--gs-single` 关掉 ensemble。
- `--beam-ours` / `--beam-gs` 默认 8（留出取前 5 的余量），可调。

## 已知边界

- 两模型方言不同：我们输出字符级 compact，GlyphStudio 偶尔带 `[,,r]` 参数或 `#(HNg)`
  笔画程序；这类串站点 `ids` 字段不一定认，页面会原样显示，标注时按需改写。
  注意 `#(HPWg)` 这种**纯字母笔画码**会被后端 `SOURCE_RE` 当成提交源标记吃掉
  （`⿱⺊#(HPWg)` → `⿱⺊#` + 源 `HPWg`），别原样入库。
- 「一致」按字符串完全相等判断，不做等价归一（`⿰木⿰日月` 与 `⿲木日月` 算不一致）。
- 字形来自 `sprites_<组>`（N=NomNaTong、T=全字库、P=旧站页位），模型训练分布与它们不完全相同；
  top-5 是提示，不是金标。
- 标注只是「标注」：写进数据仓库前还要按 `todo` #24 的口径 normalize（先 `replace_token`
  替换、再过 `ids.zi.tools`），再重跑 `link_by_ids`。带通配符那批是**改写已有的 `i`**
  （不是补空），落盘时要按 ziid 覆盖，别当新增处理。
- `run.ps1` 必须保持**纯 ASCII**：Windows PowerShell 5.1 把无 BOM 的 `.ps1` 按 ANSI 读，
  行尾的半个汉字会把换行一起吃掉，`param(...)` 被并进注释，`--port` 就丢了参数。
