# GlyphStudio 0.1.0 来源审计：产品、模型与分发账号

日期：2026-11-19
范围：两个交付包（`GlyphStudio-source-with-models-0.1.0.zip`、
`GlyphStudio-Windows-x64-standard-0.1.0.zip`）的包内元数据，以及网盘分享页的公开账号信息。
结论全部可复核，命令见 §7。

---

## 0. 一页结论

1. **产品层是 bmcc718 做的。** 代码、Web UI、PyInstaller 打包、README 与两份 docs 都出自同一人；
   包里没有任何署名，身份靠分发账号与头像闭环（§4）。公开昵称「边\*垂城」四字，
   拼音首字母 b-m-c-c 正好是 `bmcc718` 的前四个字母。
2. **IDS 模型不是他训练的。** README 原文写「IDS：**用户提供的** `lv1_accuracy_v8` 双模型」，
   随包的提供方文档指向 `/hy-tmp/ids_ocr` 与 `select_accuracy_v8.py`——这是本仓库这条线的训练机路径。
   即：模型由「用户」（甲方）提供，产品方只做打包与推理。
3. **Unicode 头是第三方模型。** `PP-OCRv6_medium_gaiji_fonts_v2`，101,997 类 CTC，
   README 同样标注「用户提供」，但它的数据来源仍匿名。
4. **时间线对得上。** vendor 代码 2026-09-15，产品代码 09-19/20，包在 09-20 构建；
   本仓库 10-19 之后才切换到 ViT 新架构。GlyphStudio 装的是 9 月那批 lv1 模型，不是 11 月的 `vitnest2_best`。
5. **对评测口径的影响：** 所谓「外部交付」是**产品**的外部，不是模型的第三方。
   IDS 支与本仓库同源，引用时应当写成「本项目的 `lv1_accuracy_v8` 模型，经 GlyphStudio 0.1.0 打包」。

---

## 1. 审计对象

| 文件 | 字节 | SHA256 | 条目 | 构建日期 |
| --- | --: | --- | --: | --- |
| `GlyphStudio-source-with-models-0.1.0.zip` | 233,335,348 | `6393d4d01db3ccc97de1465e567c05590ba11ee08929a1d62e47f434655a4b81` | 208 | 2026-09-20 |
| `GlyphStudio-Windows-x64-standard-0.1.0.zip` | 465,959,289 | `d188ca9885993250371cd11cf5019062a435ce2c88c253a2636938753eae5aff` | 2,794 | 2026-09-20 |

两个包里的 `models/` 与 `data/ids_lv1.txt` 逐字节相同；`temp/gs` 就是从 source 包抽出来的副本。
Windows 包的 `GlyphStudio.exe`（40,180,357 字节）版本资源全空：CompanyName、FileDescription、
ProductName、LegalCopyright 都没有值，也没有内嵌 `C:\Users\...` 构建路径。

---

## 2. 包内结构与时间线

source 包的非许可证条目（`GlyphStudio-source-0.1.0/` 下）：

```
data/ids_lv1.txt                 2,161,633   增强 IDS 字典，102,033 行
docs/IDS-结构匹配算法.md             4,864   结构匹配约定（结合律、多路径展开、上限）
docs/验证记录.md                    2,685   2026-09-20 的功能与设备验证
glyphstudio/                     13 个模块  server / inference / jobs / storage / matching ...
glyphstudio/vendor/              7 个文件   backbone_torch、ids_model、beam_batch、canonical_output ...
GlyphStudio.spec                    935    PyInstaller 配置
launch.py                         2,107
tools/package_release.py          5,030    打包、manifest、许可证收集
web/                              app.js / index.html / style.css
models/                           ids 双模型 + unicode onnx + manifest
licenses/                         依赖许可证、IDS-MIT、ids-model/ 提供方说明
```

时间戳分布：vendor 代码 `2026-09-15 16:24–20:39`，产品代码 `2026-09-19 23:18 – 09-20 09:28`，
Windows 构建 `09-20 09:26`。包内没有 `.git`、没有 `.pyc`、没有任何作者字段或邮箱。

---

## 3. 模型与数据

| 文件 | SHA256 | 说明 |
| --- | --- | --- |
| `models/ids/model.pt` | `8eff12b078a4e8748d0d7d158b22e9df477d9f9a103ca38c35fd3de9ee30b460` | 导出哈希与 `inference_config.json` 的 `export_sha256` 一致 |
| `models/ids/ensemble_1.pt` | `21de62d85772220e8c31ee82fe5d1fa867864e75ac4c94ebdcf35242d59891ac` | 同上 |
| `models/unicode/model.onnx` | `78367b92ea954129eac2153aa6f0ace6a32b087b45456d322658135c057f0aca` | PP-OCRv6_medium_gaiji_fonts_v2，3×48×320，101,997 类 |
| `data/ids_lv1.txt` | `1f1db7d24767d7622da109ce17f9a3acdb0b61d2b86a314e971f2f2d00a8dbf3` | 与 `temp/gs/data/ids_lv1.txt` 相同 |

`model.pt` 的 `args` 直接写着训练来源：

```
data        = /hy-tmp/ids_ocr/data/prepared_fonts_v4
run         = lv1_diverse_v4
steps       = 12000（导出 @10000）
dim/layers  = 256 / 4
initialize_from = /hy-tmp/ids_ocr/runs/lv1_compact_v2/best.pt
ensemble_1  = lv1_synthetic_v7 @6000
```

`inference_config.json`：`beam_size: 5`、`merge_equivalent_paths: true`、
`default_output: "one highest-ranked IDS"`、`probability_note` 声明分数未校准。

**关于 `lv1_accuracy_v8`：** `models/manifest.json` 把它写成 `ids_model`，但两个 checkpoint 的
`args.run` 是 `lv1_diverse_v4` / `lv1_synthetic_v7`。提供方文档里的 `select_accuracy_v8.py`
说明它是**导出/选择标签**（从 v8 这批实验里挑出的一对），不是单次训练 run 名。
写引用时不要把它当成一次训练。

`licenses/ids-model/README.zh-CN.md` 是提供方原文：

> 原始项目数据和训练检查点保留在 `/hy-tmp/ids_ocr`。本轮入口依次是 `run_tree_experiment.py`、
> `synthetic_dataset.py`、`run_synthetic_experiment.py`、`run_soup_experiment.py`、
> `select_accuracy_v8.py`；这些是已完成的单次实验脚本，不应无意重复启动。

这几个脚本不在本仓库的 git 历史里（`git log -S` 全部为空），说明 9 月那批 lv1 实验发生在
服务端目录，不在本仓库；本仓库是 10-19 之后重新起步的 ViT 路线。

---

## 4. 分发账号与头像

### 4.1 同一账号

用百度网盘的公开 `shorturlinfo` 接口查询五个分享链接（surl 见 §7，提取码不记录）：

| 分享 | uk | shareid |
| --- | --: | --: |
| GlyphStudio source | **4193955900** | 60680889344 |
| GlyphStudio Windows standard | **4193955900** | 67717300248 |
| GlyphStudio Windows cuda | **4193955900** | 63973845412 |
| DaxiWorkbench（摹本大系数字化） | **4193955900** | 11222191498 |
| 《商周青铜器铭文暨图像集成》（bmcc718 在 FreeMdict 发布） | **4193955900** | 44924716358 |
| 对照：另一位用户的《字海叶典》 | 1898890058 | 829156894 |

账号 `4193955900` 的公开资料：昵称 `边*垂城`（百度打码中间一字），签名「暂无签名」，
头像 110×110 JPEG，sha256 `cca4d80a23d04cbbc496ef449739646712816b7c3ab24bacbb7545b388f2d0c4`。
按四字昵称补全为「边牧垂城」时，首字母正好是 **b m c c**，与 `bmcc718` 对应。

### 4.2 头像

FreeMdict 上 `bmcc718` 的头像（90×90 JPEG，sha256
`267902ab6c0ec231c2462652945d1447436f97972a4a345e856714e603bf5b52`）与上面这张是同一张照片：

- ORB 特征匹配 186 个好匹配，最佳 Hamming 距离 11（两张 90–110 px 的图，这个数量只可能是同图）；
- dHash 距离 11/64，NCC 0.51——差异来自裁切：论坛头像是猫脸局部放大，网盘头像是原图。

### 4.3 结论与边界

分享 GlyphStudio 的百度账号，就是发布《商周青铜器》词典的账号，也就是 `bmcc718`。
控制组给出不同 uk，说明这不是接口返回的固定值。

但**同一账号 ≠ 代码作者**。这一层是「分发者」，再加上产品匿名、领域一致（外字字体、OCR 评测、
古文字），可以推到「产品作者」，仍不是署名级证据。文档里建议写成：
「产品作者/分发者：`bmcc718`（百度 uk=4193955900，昵称 边\*垂城）」。

> 本文档只记录公开可见的账号元数据（uk、打码昵称、头像哈希），不记录提取码、完整分享链接或任何实名信息。

---

## 5. 证据强度

| 命题 | 证据 | 强度 |
| --- | --- | --- |
| GlyphStudio 由 `bmcc718` 的账号分发 | 五个链接同一 uk + 同一头像 + 控制组 | **强** |
| `bmcc718` 是产品作者（代码/UI/打包） | 分发账号 + 产品刻意匿名 + 领域一致；无署名 | 中强 |
| IDS 双模型与 lv1 数据来自本仓库这条线 | `/hy-tmp/ids_ocr`、`select_accuracy_v8.py`、`export_sha256`、checkpoint args | **强** |
| Unicode 头（gaiji_fonts_v2）的提供者 | 只有「用户提供」四个字 | 未定 |
| `bmcc718` 的真实身份 | 全网无其他痕迹（GitHub 0、昵称搜索 0） | 未定 |

---

## 6. 对评测口径的影响

- `HISTORY.md` §5.15 说「外部交付里装的是本项目的两个模型」，现在可以写得更准确：
  **这是本项目的 `lv1_accuracy_v8` 模型，由 `bmcc718` 打包成 GlyphStudio 0.1.0 交付回来。**
- 因此「我们 vs GlyphStudio IDS 支」不是两个独立系统之比，而是**同一批权重的两种打包**。
  跨系统表里应加一列「同源」并注明，而不是只写「外部」。
- Unicode 头的 0.9982 与曝光问题（§5.18、§6.9）不受影响：那是另一颗模型、另一套数据。
- 产品 README 自己声明「模型训练数据授权范围沿用模型提供者的授权」，所以模型权利仍在提供方，
  产品代码则没有附带自己的许可证文件（包里只有依赖许可证与 IDS 的 MIT）——再分发前需要作者确认。

---

## 7. 复现

```bash
# 1) 包内容与哈希
python - <<'PY'
import zipfile, hashlib
p = 'GlyphStudio-source-with-models-0.1.0.zip'
with zipfile.ZipFile(p) as z:
    print(len(z.infolist()))
    print(hashlib.sha256(open(p,'rb').read()).hexdigest())
    print(hashlib.sha256(z.read('GlyphStudio-source-0.1.0/models/ids/model.pt')).hexdigest())
PY

# 2) 分享者账号（公开接口，不需要提取码）
curl -s 'https://pan.baidu.com/api/shorturlinfo?shorturl=1T21-WqOSUfyZdJe0Fo14FQ'
# -> {"shareid":60680889344,"uk":4193955900,...}

# 3) 账号公开资料（昵称与头像）
curl -s 'https://pan.baidu.com/pcloud/user/getinfo?query_uk=4193955900'

# 4) 头像比对
python - <<'PY'
import cv2
a = cv2.imread('bmcc718.jpg'); b = cv2.imread('baidu_4193955900.jpg')
a = cv2.resize(a,(360,360)); b = cv2.resize(b,(440,440))
orb = cv2.ORB_create(nfeatures=800)
ka,da = orb.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),None)
kb,db = orb.detectAndCompute(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),None)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
print(sum(1 for m in bf.match(da,db) if m.distance < 60))  # 186
PY
```

五个分享的 surl：`1T21-WqOSUfyZdJe0Fo14FQ`、`17MIxCvdNe9eKnowSlw7qMQ`、
`19THFmWGzVUubuzVaCEkIwQ`、`1BI3Odd51nyS9_r6owqpDYA`、`1cD9Ky9Mv_Mc-L1NW_R6Fag`；
对照 `1qN2Hqw9hJAasS1iqMbWSGw`。

---

## 8. 未决

1. `PP-OCRv6_medium_gaiji_fonts_v2` 与 `gaiji_fonts_v2` 数据是谁提供的——这是最后一个没有出处的环节；
2. `bmcc718` 的实名与联系方式（公开渠道没有）；
3. 产品代码的许可证（包内未见）——若要再分发或商用，需要作者确认；
4. 9 月的 lv1 实验脚本（`select_accuracy_v8.py` 等）不在本仓库，若要完整复现 9 月那批权重，需要那份服务端代码或至少导出记录。
