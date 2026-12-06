# 汉字海 · IDS 工作台

把《汉字海》（2018）正文 **102,434 条**字头接进一个本地前端：每条字头按 PDF 坐标实时切图，
同时跑本项目的 `compactStruct` 与 GlyphStudio 的 IDS 双模型，各给 top-5 候选，人工定稿。
标注只落本地，不改 `yedict-data`。

![当前单字](docs/overview.png)

## 启动

```powershell
cd D:\Github\ocr
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe hanzihai\server.py
# http://127.0.0.1:8766
```

首次预测会在后台加载两个模型（约十几秒），之后每页（48 条）约 2 秒。
换端口用 `--port 8767`；换数据/PDF：

```powershell
.\.venv\Scripts\python.exe hanzihai\server.py --hh-dir D:\...\_zihai\hh --pdf D:\...\汉字海.pdf
```

也可以双击 / 运行 `hanzihai\run.ps1`（纯 ASCII，PowerShell 5.1 可用）。

## 数据从哪来

| 文件 | 内容 |
| --- | --- |
| `yedict-data/_zihai/hh/ZI.ndjson` | 条目 1–65,536，ZI0000–ZIFFFF |
| `yedict-data/_zihai/hh/ZJ.ndjson` | 条目 65,537–102,434，ZJ0000–ZJ9021 |

每条含 PDF 页（452–2648）、字头框 `x/y/w/h`（内嵌扫描图像素坐标）、部首、笔画、OCR 到的
Unicode 码位。ZIID 规则见 `yedict-data/_zihai/hh/hzh_ziid.py`：

```
ziid = Z + B36[18 + (entry-1)//65536] + (entry-1)%65536 的 4 位十六进制
```

字形不预切：`/glyph/<ZIID>.png` 按需从 PDF 取该页、裁框、白底居中、写
`hanzihai/data/glyphs/` 缓存。PDF 页图有 6 页 LRU 缓存。

## 模型

| 列 | 权重 | 说明 |
| --- | --- | --- |
| 咱的模型 | `temp/gen/compactStruct_best.pt` | 字符级 compact 方言；load 一次，批推理 |
| GlyphStudio | `temp/gs/models/ids/model.pt` + `ensemble_1.pt` | 按它自己的 `inference_config.json` 双模型 ensemble |

预处理对扫描件做了统一：先判黑白极性，再用 `canonicalize_glyph` / GlyphStudio 的
`normalize_image` 去边、居中、缩放到训练分辨率。候选原样显示，包含 `#(...)` 笔画程序、
`{?n ...}` 引用等方言；保存前只做 IDS 语法软检查，不合法会给 warning 但仍保存。

## 直接导入 ghzh.tsv（不再人工标注）

`D:\Softwares\qq\document\ghzh.tsv` 是 `条目号<TAB>IDS` 的 GHZH 表（22,092 行，22,078 个唯一条目）。
可以直接把它灌成标注，跳过逐条人工标注：

```powershell
# 本地 ids_lv1 反表折叠 + 兼容字折算；不连 ids.zi.tools
.\.venv\Scripts\python.exe hanzihai\import_ghzh.py --local --write

# 服务可用时用 ids.zi.tools 的 lv1（推荐，能把更多写法折成整字）
.\.venv\Scripts\python.exe hanzihai\import_ghzh.py --write
```

- 只补**没有标注**的条目，已有的手工/模型标注不覆盖。
- `source` 写 `ghzh`；页面会显示「GHZH 导入」。
- normalize 结果和每一步动作落 `hanzihai/data/ghzh_normalize.ndjson`。
- 之后自动批量跑 linker，更新 `data/links.ndjson` 和 `data/goto/`。
- `--local` 的折叠使用 `ids/ids_lv1.txt` 反表；`ids.zi.tools` 当前 502 时也能先把 ids 补进去。
  服务恢复后加 `--refresh-ghzh` 重跑，只覆盖 `source=ghzh` 的行，不动人工标注。

当前本机已导入 **22,062** 条 GHZH 辅助值，另有约 80 条逐条单字标注。页面进度只按单字标注算，
GHZH 单独列为「GHZH 辅助」，不再算进「已标注」。
这一轮已用 `ids.zi.tools` 实际过了一遍：22,059 条原样、16 条 rewrite、3 条收敛成单字、1 条服务
算不出；`--local` 只作为服务 502 时的兜底。服务恢复后可用
`--refresh-ghzh --write` 重跑，只覆盖 `source=ghzh` 的行。

## 标注后的联动：lv1/lv2 → yedict-data → goto 预览

保存一条 IDS 后，服务端自动做四步：

1. **转 lv1/lv2**：调 `ids.zi.tools/json`，取这条写法折叠后的两级（结果缓存到
   `data/lv_cache.json`，同一串不重复请求）。
2. **匹配 ids**：在 `yedict-data/char/U*.ndjson`、`W*.ndjson` 的 `i` 里找同一写法；
   lv1/lv2 是单字时，再用 U/W 记录的 `z` 精确匹配，避免「一」被部首 ⼀ 或笔画 ㇐ 抢走。
3. **准备两级 goto**：
   - `ZI/ZJ → U/W`：有唯一匹配时，写一条 `{"s":"ZI0000","d":"U04E00"}`；
   - `Z0–ZH → ZI/ZJ`：`yedict-data/books/zihai` 里旧《中华字海》页位 `t` 正好指到这个
     U/W 时，写 `{"s":"Z00101","d":"ZI0000"}`。
   两级链保持 `Z页位 → 汉字海条目 → U/W`，不把中间层抹掉。
4. **落预览**：只写 `hanzihai/data/goto/`，不改 yedict-data：

```
data/goto/goto_hz.ndjson    Hanzihai → U/W
data/goto/goto_z.ndjson     Z0–ZH → Hanzihai
data/goto/report.tsv        每条标注的 lv1/lv2、目标、Z 页位数、失败原因
```

规则：
- 码位（Hanzihai 条目的 `code`）是精确答案：Hanzihai 本条目优先 `goto` 码位对应的 U；
  ids 匹配到的目标只作为旧 Z 页位的挂接依据，这样 `Z00102 → ZI0003 → U20120` 的两级链才成立。
- 没有码位（43,387 条）或码位在 U 里不存在时，按 ids/lv2 匹配 U/W。
- 只接**唯一**候选；同写法多个 U/W（撞形）留在 `report.tsv`，不硬接。
- **逐条标注优先于 GHZH 总表**：GHZH 导入只补空缺，`source=ghzh` 的链接先处理；
  同一个旧 Z 页位如果也被逐条标注命中，逐条标注覆盖 GHZH。
- 同一个旧 Z 页位被多条同类标注命中时，后保存的覆盖先保存的。
- 人工裁决放 `link_overrides.json`：
  - `entries`：指定某个 Hanzihai 条目的目标；例如 `ZI0020 → WC000A`、`ZI0023 → U04E0E`；
  - `goto`：额外准备的 redirect 行，例如 `WC000B → WC000A`、`PA0831 → WC000A`、
    `Z00129 → U04E0E`。
  人工指定优先于 ids/lv 自动匹配，`goto_extra.ndjson` 单独落盘。
- `data/goto` 是预览。确认后可以：

```powershell
.\.venv\Scripts\python.exe hanzihai\apply_goto.py --only extra          # 只看人工指定
.\.venv\Scripts\python.exe hanzihai\apply_goto.py --only extra --write  # 只写人工指定
.\.venv\Scripts\python.exe hanzihai\apply_goto.py --write               # 全部预览行都写
```

  `apply_goto.py` 只追加 `{s,d}`，不覆盖已有同源行，冲突只报告。
  注意：ZI/ZJ 本身还没有进 `char/`，站点要能显示得先导入这批条目。

![联动面板](docs/link.png)

![goto 汇总](docs/goto.png)

批量给已有标注重跑：

```powershell
.\.venv\Scripts\python.exe hanzihai\link.py
.\.venv\Scripts\python.exe hanzihai\link.py --offline   # 不请求 zi.tools
```

## 预跑全量（可选）

前端按页自动补跑，不预跑也能用。想离线跑完：

```powershell
# 先停掉 server，避免两个进程各占一份 GPU 权重
.\.venv\Scripts\python.exe hanzihai\prefetch.py --limit 2000
.\.venv\Scripts\python.exe hanzihai\prefetch.py            # 全量，可中断续跑
```

结果追加到 `hanzihai/data/predictions.ndjson`，前端启动时自动载入；已有缓存的条目跳过。
全量 10 万条按当前 4060 Ti 约 1.5–2 小时（两模型合计），仅供参考。本机缓存里已有前 1,000 条，
所以首屏和开头几十页不用等模型；`data/` 不入库，换机器后需要重新预热或按页自动跑。

## 页面

- 顶栏：两个模型状态、已预测条数、goto 准备计数、导出**单字标注** TSV。
- 界面口径：**单字标注为主，GHZH 总表只作辅助**。卡片绿色「已标」只代表逐条标注；
  GHZH 值用橙色虚线显示为「GHZH 辅助」，不算已标；有 GHZH 时会**自动预填到单字标注框**，
  直接保存即可转成单字标注。没有 GHZH 时，两模型 top-1 完全一致、或 top-1 的 lv1 折叠结果一致，
  也会自动预填；本地折叠和服务端不一致时，会用 `/api/lv1` 再核一次。
  进入新条目时，只要单字标注框有预填内容，就会**自动保存**；看着没问题可直接下一条。
  「已标注」筛选只列逐条标注；另有「有总表」筛选。

![GHZH 只作辅助](docs/ghzh.png)
- 检索：条目号（`1`–`102434`）、ZIID（`ZI0000`）、码位（`U+4E00` 或 `4E00`）、部首；
  筛选全部 / 未标注 / 单字已标 / 有总表 / 无码位 / 有码位。
- **主页一次只显示当前这一个字**：字头/属性在左，两模型 top-5 在右，下面是单字标注输入；
  在 1366×768 和 1440×960 下整页不滚动即可看完。goto 联动默认展开，内容排成一行多列，
  窄屏时自动收紧顶部信息。
- 底部「上一条 / 下一条」、`←` / `→` 切换；顶部「跳至第 N 条」按筛选后的顺序定位。
  「第一个未标」按钮随时切回「未标注」并从第一条开始。
  默认筛选「未标注」，所以打开就是当前待标的字。保存并跳到下一条后，底栏会留一个
  「刚标注 ZIxxxx」按钮，点它切回「全部」并把刚标的那一条调出来；刷新页面也还在
  （存在 localStorage）。
- `←` / 「上一条」先走浏览历史；刷新后停在筛选第 1 条时，左键回到书内上一条
  （例如 343 → 342），不会因为 `offset=0` 被禁用。
- 保存后自动转 lv1/lv2、匹配 U/W、准备 goto；点「保存并下一条」在未标注筛选下直接换到
  下一个待标字。
- 页面下方出现「联动 / goto 准备」：lv1/lv2、匹配到的 U/W、准备的 Hanzihai goto、
  可挂接的 Z0–ZH 页位；每条 goto 都配 **源/目标雪碧图**（Hanzihai 用 PDF 切图，U/W 用
  `sprites_u|w`，Z 页位用 `open-data/zh1.0/sprites`）；顶栏「goto 准备」里每条 goto 排成
  **一行多列**的缩略图卡片，横向滚动，不再堆成长表。
- 进度条按全库 102,434 条、只算单字标注；GHZH 辅助单独计数。

标注存 `hanzihai/data/annotations.ndjson`，导出列：
`ziid / entry / page / ids / source / ours_top1 / gs_top1 / saved_at`。
`source` 按保存那一刻的候选判断（`both` / `ours` / `gs` / `manual`）。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/bootstrap` | 统计、模型状态、PDF 状态 |
| GET | `/api/items?offset=&limit=&q=&filter=` | 分页条目 + 缓存预测 + pending 列表 |
| GET | `/api/locate?q=` | 条目号 / ZIID / 码位 → 全库索引 |
| POST | `/api/predict` | `{"ziids":[...]}`，最多 120 条，跑两模型 |
| POST | `/api/annotate` | `{"ziid":"...","ids":"..."}`，`ids=""` 清除；返回标注 + `link` 联动结果 |
| GET | `/api/goto` | goto 预览（计数 + 前 500 条 Z 行） |
| GET | `/api/goto/export?kind=hz\|z` | 下载 `goto_hz.ndjson` / `goto_z.ndjson` |
| GET | `/api/export.tsv?source=single\|ghzh\|all` | 默认只导单字标注（不含 GHZH 总表） |
| GET | `/glyph/<ZIID>.png` | Hanzihai 字头切图 |
| GET | `/sprite/<U/W/Z 页位>.png` | U/W 字形、旧字海 Z 页位书影 |

## 已知边界

- 字形是扫描书影，不是字体渲染；同一字在书上的异体/讹形会直接影响模型候选。
- 两个模型都偏向「能拆的写法」，对独体字和极生僻字经常给笔画程序或单字，top-1 只作提示。
- Hanzihai 条目的 `code` 来自 OCR，缺 43,387 条；有码位时，它同时作为 Hanzihai→U 的精确目标和
  Unicode 查证链接，ids/lv 匹配则用于旧 Z 页位的挂接。
- 页面按 48 条渲染，102,434 条约 2,135 页；不要一次请求 `limit` 超过 120。
- PDF 不可用（换机器/路径）时服务仍能启动，但字形 404、预测不可用；用 `--pdf` 指定。
- 这是本地工作台，默认只监听 `127.0.0.1`，没有鉴权。
