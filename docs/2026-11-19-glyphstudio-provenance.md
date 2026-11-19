# GlyphStudio 0.1.0 来源审计：产品、模型与分发账号

日期：2026-11-19（**当天下午据架构证据更正过一次，见 §3.5**）
范围：两个交付包（`GlyphStudio-source-with-models-0.1.0.zip`、
`GlyphStudio-Windows-x64-standard-0.1.0.zip`）的包内元数据，以及网盘分享页的公开账号信息。
结论全部可复核，命令见 §7。

---

## 0. 一页结论

1. **产品层是 bmcc718 做的。** 代码、Web UI、PyInstaller 打包、README 与两份 docs 都出自同一人；
   包里没有任何署名，身份靠分发账号与头像闭环（§4）。公开昵称「边\*垂城」四字，
   拼音首字母 b-m-c-c 正好是 `bmcc718` 的前四个字母。
2. **IDS 支是独立第三方实现，与本仓库不同源。** README 写「IDS：**用户提供的** `lv1_accuracy_v8`
   双模型」，但架构指纹是 PPLCNetV4Medium + 4 层 `nn.TransformerDecoder` + `output_bias` +
   **3,459** 词表；本仓库任何 checkpoint 都是 Swin/ViT 编码器 + 自写 decoder（`cross_attn`/`mlp`）
   + `lm_head`，词表 380，且仓库里没有任何 PPLCNet 训练记录（§3）。
   `lv1_accuracy_v8` 是**打包方给的导出标签**，不是我们任何一次训练。
3. **Unicode 头是第三方模型。** `PP-OCRv6_medium_gaiji_fonts_v2`，101,997 类 CTC，
   3×48×320，README 同样标注「用户提供」，数据来源仍匿名。
4. **时间线：** vendor 代码 2026-09-15，产品代码 09-19/20，包在 09-20 构建；本仓库 10-19 之后
   才切到 ViT 新架构。两者是并行发展的两条线，不是同一条线的两个阶段。
5. **对评测口径的影响：** GlyphStudio 是**真第三方**，0.9646 / 0.9734 / 0.9982 都是外部系统
   在本尺子上的成绩，不是自家权重的另一种打包。它是否在训练中见过 Ext J holdout
   **包内无法核实**，所以零样本列只能写「未知」，不能写「❌」。它只写一层（lv1）分解、
   词表 3,176 个部件汉字，`vs_ids` 上限 0.7551——0.7432 是这个**输出语言的设计上限**，
   不是模型弱。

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
glyphstudio/vendor/              7 个文件  backbone_torch、ids_model、beam_batch、canonical_output ...
GlyphStudio.spec                    935   PyInstaller 配置
launch.py                         2,107
tools/package_release.py          5,030   打包、manifest、许可证收集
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
| `data/ids_lv1.txt` | `1f1db7d24767d7622da109ce17f9a3acdb0b61d2b86a314e971f2f2d00a8dbf3` | 2,161,633 B |

`inference_config.json` 的 provenance 记着这两个权重的来源：

```
model.pt     ← /hy-tmp/ids_ocr/runs/lv1_diverse_v4/best.pt   @10000
               source_sha256 1d45882849a851827bcc8b3c988daf61a977557c9d259f1d1e3012fc2f82e6bf
ensemble_1   ← /hy-tmp/ids_ocr/runs/lv1_synthetic_v7/best.pt @6000
               source_sha256 3c40abd4a69c272ee81672ee1e8204fec891d5f5347af5850ef85524c65e040b
```

`model.pt` 的 `args` 是**它自己那套训练脚本**的字段：

```
data        = /hy-tmp/ids_ocr/data/prepared_fonts_v4
run         = lv1_diverse_v4
steps       = 12000（导出 @10000）
dim/layers  = 256 / 4
initialize_from = /hy-tmp/ids_ocr/runs/lv1_compact_v2/best.pt
backbone_lr = 5e-06   decoder_lr = 1e-4   long_boost = 2.0   extended_boost = 4.0
patience    = 5   min_delta = 1e-3   freeze_steps = 0   scale_jitter = 0.12
```

`inference_config.json`：`beam_size: 5`、`merge_equivalent_paths: true`、
`default_output: "one highest-ranked IDS"`、`probability_note` 声明分数未校准。

### 3.1 架构指纹：与本仓库逐项不符

| | 包里的 `model.pt` | 本仓库 |
| --- | --- | --- |
| 编码器 | `backbone.conv1.stem1.conv.*` → PPLCNetV4Medium；`vendor/backbone_torch.py` 首行即「Derived from PaddlePaddle/PaddleOCR rec_lcnetv4.py (Apache-2.0)」 | `encoder.stages.*`（自训 Swin，9 月）或 `encoder.vit.*`（ImageNet-21k ViT-S/16，11 月） |
| 解码器 | PyTorch 内置 `nn.TransformerDecoder`：`self_attn` / `multihead_attn` / `linear1` / `linear2` / `norm1..3`，4 层，dim 256 | 自写 `DecoderBlock`：`self_attn` / `cross_attn` / `mlp`，3 层，dim 256 |
| 输出层 | `output_bias`（独立 bias） | `decoder.lm_head`（与 `token_embed` 绑定） |
| 词表 | **3,459** = 3,176 部件汉字 + 136 笔画程序 + 16 算子 + 131 带参算子 | 9 月 64 / 65 / 1145；11 月 380 |
| 张量数 | 201 | 306（9 月）/ 214（11 月） |
| checkpoint 结构 | `{model, vocab, args, step, best}` | `{epoch, model_state_dict, optimizer_state_dict, val_loss, config}`（9 月）；`{model_state_dict, vocab_size, args, …}`（11 月） |
| 训练器字段 | `data` / `run` / `dim` / `layers` / `backbone_lr` / `decoder_lr` | `data_root` / `run_name` / `embed_dim` / `dec_depth` / `enc_stages` / `init_from` |

四项独立指标（编码器族、输出层名、词表、训练器 schema）同时不同，不可能是同一份权重的
两种打包。`vendor/ids_model.py` 也不是 `tools/train_gen.py` 的网络：它用
`marginal_from_scores` 的边际损失、`tree_position` 的树位置编码和按 token arity 的
slot 文法掩码，这几样本仓库都没有。

### 3.2 连数据都不是同一份

包里的 `data/ids_lv1.txt` 是 **2,161,633 B**（102,033 行，增补过），SHA256
`1f1db7d2…`；本仓库 `ids/ids_lv1.txt` 是 **2,160,695 B**，SHA256 `6ba9279c…`。
两者相差 938 字节，不是同一个文件。

产品 README 自己说明了这份字典的来路，而且和模型是同一批交付：

> - Unicode：用户提供的 `PP-OCRv6_medium_gaiji_fonts_v2`，转换为 ONNX……
> - IDS：用户提供的 `lv1_accuracy_v8` 双模型与输出规范化规则。
> - IDS 数据：用户提供的 lv1 多路径字典，MIT 许可证见 `licenses/IDS-MIT.txt`。
> - 随附模型原始说明、PaddleOCR Apache 2.0 文本和依赖许可证见 `licenses/`。

也就是说模型、字典、输出规范化规则是**一整批外部输入**，打包方只做推理与界面。
这同时解释了为什么它的字典比我们的多 938 字节：那是供货方增补过的版本，不是我们的
`ids/` 仓库（顺带说明：`licenses/` 里的 PaddleOCR Apache-2.0 文本对应的是**它自己**
移植 `rec_lcnetv4` 的那份骨干代码，不是我们引入的依赖）。

### 3.3 关于 `lv1_accuracy_v8`

`models/manifest.json` 把它写成 `ids_model`，但两个 checkpoint 的 `args.run` 是
`lv1_diverse_v4` / `lv1_synthetic_v7`。提供方文档里的 `select_accuracy_v8.py` 说明它是
**导出/选择标签**（从 v8 这批实验里挑出的一对），不是单次训练 run 名。
本仓库没有任何叫 `lv1_*` 的 run，`git log -S` 也搜不到这些脚本——它们属于对方那台机器。

### 3.4 `licenses/ids-model/README.zh-CN.md` 原文

> 原始项目数据和训练检查点保留在 `/hy-tmp/ids_ocr`。本轮入口依次是 `run_tree_experiment.py`、
> `synthetic_dataset.py`、`run_synthetic_experiment.py`、`run_soup_experiment.py`、
> `select_accuracy_v8.py`；这些是已完成的单次实验脚本，不应无意重复启动。

这些脚本名在本仓库都不存在。`/hy-tmp` 是恒源云 GPU 实例的标准数据盘路径，`ids_ocr`、
`lv1_*`、`prepared_fonts_*` 是这一行里最自然的命名——它们只能说明「对方也在一台云实例上
训练 IDS OCR」，不能说明是我们的机器。

### 3.5 早先为什么会判成「同源」

初版把「README 说模型是用户提供的」+「路径里有 `ids_ocr`、run 名有 `lv1_`」读成了
「用户 = 我们」，于是写成「本项目的权重被对方打包」。三处都不成立：README 里「用户提供」
覆盖的是**模型、字典、输出规范化规则**三项，是一整批外部输入（§3.2），指向一个供货方；
路径与 run 名只是这一行的通用命名（§3.4）；而 §3.1 的四项指纹与本仓库逐项不同，
且与 `HISTORY.md` §5.16.1（2026-11-13 就记下 PPLCNetV4 + 4 层 TransformerDecoder、
词表 3,459）自相矛盾。**结论：这是第三方模型，与本仓库无关。** 具体是谁，包内没有可判定
的信息（见 §8）。

---

## 4. 分发账号与头像

### 4.1 同一账号

用百度网盘的公开 `shorturlinfo` 接口查询五个分享链接（surl 见 §7，提取码不记录）：

| 分享 | uk | shareid |
| --- | --: | --- |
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
| IDS 支与本仓库**同源** | — | **否**：编码器族、输出层名、词表、训练器 schema、数据文件五项均不同（§3.1、§3.2） |
| IDS 支是 PPLCNetV4 + 4 层 TransformerDecoder | `backbone_torch.py` 首行注释 + 201 个张量的键名与形状 | **强** |
| IDS 支的训练清单是否覆盖 Ext J holdout | 包内无训练清单、无数据索引 | **未定** |
| Unicode 头（gaiji_fonts_v2）的提供者 | 只有「用户提供」四个字 | 未定 |
| `bmcc718` 的真实身份 | 全网无其他痕迹（GitHub 0、昵称搜索 0） | 未定 |

---

## 6. 对评测口径的影响

- **跨系统表里 GlyphStudio 是真第三方**：不加「同源」列，0.9646 / 0.9734 / 0.9982 都是它的
  成绩。引用时写「GlyphStudio 0.1.0，IDS 支 / unicode 头」即可。
- **零样本一栏只能写「未知」。** 初版写的「❌（训练见过 holdout）」没有任何包内证据；能核实的
  只有我们自己的零样本性（`is_extj` 过滤 + 文件名交集 0）和它的**闭集性**（101,997 类词表
  覆盖全部 Ext J 字，所以 unicode 头的 0.9982 不可能是零样本）。
- **`vs_ids` 的 0.7432 要解释成设计上限。** 它写一层分解、只有 3,176 个部件字，
  表达能力在 0.7551 封顶——所以这一栏我们领先 14.5 点说明的是「能写 lv0/lv2」的价值，
  而不是「模型识别得更准」。论文里必须这么写，否则是把语言差异记成能力差异。
- **`vs_char` 的 3.0 点差距（0.9344 vs 0.9646）目前没有已证实的解释。** 唯一量过的是
  「见过这 4,405 行」在我们模型上的价格：+3.56（`vitexp_best`，0.9700），与 3.0 同量级；
  但它是不是同一个原因，取决于一个无法核实的假设。
- Unicode 头的 0.9982 与曝光问题（§5.18、§6.9）不受影响：那是另一颗模型、另一套数据。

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

# 2) 架构指纹：键名、张量数、词表长度
python - <<'PY'
import torch
ck = torch.load('temp/gs/models/ids/model.pt', map_location='cpu', weights_only=False)
print(sorted(ck['args'])[:8], len(ck['model']), len(ck['vocab']))
print([k for k in ck['model'] if 'attn' in k][:4])   # self_attn / multihead_attn
PY

# 3) 分享者账号（公开接口，不需要提取码）
curl -s 'https://pan.baidu.com/api/shorturlinfo?shorturl=1T21-WqOSUfyZdJe0Fo14FQ'
# -> {"shareid":60680889344,"uk":4193955900,...}

# 4) 账号公开资料（昵称与头像）
curl -s 'https://pan.baidu.com/pcloud/user/getinfo?query_uk=4193955900'

# 5) 头像比对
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
2. **IDS 双模型是谁训练的**：包内只留下 `/hy-tmp/ids_ocr` 这台机器和一组 run 名，没有训练数据清单、
   没有作者字段。若要引用它，只能写「第三方提供、来源未披露」，不能挂到任何一方的名下；
3. `bmcc718` 的实名与联系方式（公开渠道没有）；
4. 产品代码的许可证（包内未见）——若要再分发或商用，需要作者确认。
