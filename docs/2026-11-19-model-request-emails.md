# 索取模型：联系方式与邮件模板（2026-11-19）

目标：向三篇直接相关工作的作者索取 checkpoint / inference code，用于同一套
open-vocabulary image-to-IDS 评测。以下邮箱均来自论文首页、作者主页或 arXiv HTML，
不是猜测。

## 联系方式

### 1. Lin, Wang, Hung — IVCNZ 2025

论文：*Transformer-Based Approaches to Description Sequence Generation for Chinese Characters*  
DOI: `10.1109/IVCNZ67716.2025.11281838`

| 作者 | 角色 | 邮箱 |
| --- | --- | --- |
| Hsiang-An Wang（王祥安） | 中央研究院历史语言研究所 / 数位文化中心，研究助技师 | `sawang@gate.sinica.edu.tw` |
| Zheng-Yuan Lin | 合作者 | 未找到公开邮箱 |
| Li-Ling Hung | 真理大学 CSIE | 未找到公开邮箱 |

说明：论文没有标 corresponding author；Wang 是唯一有公开邮箱的作者。信里请他转发给
Lin / Hung。主页：<https://www1.ihp.sinica.edu.tw/en/Fellows/Hsiang_An_WANG>

### 2. DTRNet — ACM MM 2026

论文：*DTRNet: Dual Text-Radical Decoding for Handwritten Chinese Text Recognition with
Faked Character Detection*  
arXiv: `2608.05848`

| 作者 | 角色 | 邮箱 |
| --- | --- | --- |
| Hua Huang（黄华） | 通讯作者（按末位作者推断） | `huahuang@bnu.edu.cn` |
| Lin Zhu（朱林） | 合作者 | `linzhu@bnu.edu.cn` |
| Runrui Li（李润瑞） | 第一作者 | `runruili@mail.bnu.edu.cn` |

建议 To: Hua Huang，Cc: Lin Zhu、Runrui Li。三个地址都来自 arXiv HTML 首页。

### 3. IDSpect — arXiv 2609.37569

论文：*Decompose Radicals, Then Reward: Fine-Grained Inspection for Accurate Chinese Text
Rendering*  
arXiv: `2609.37569`

| 作者 | 角色 | 邮箱 |
| --- | --- | --- |
| Zhineng Chen（陈智能） | 通讯作者（论文标 †） | `zhinchen@fudan.edu.cn` |
| Yazhen Xie | 共同一作 | 未找到公开邮箱 |
| Xingsong Ye | 共同一作 | 未找到公开邮箱 |

论文没有放代码/权重链接；信里直接要 expert IDS recognizer。

---

## 模板 A：DTRNet（有代码、无 checkpoint）

**Subject:** Request for DTRNet checkpoint for an academic image-to-IDS comparison

Dear Professor Huang,

We are studying open-vocabulary image-to-IDS recognition and are preparing a benchmark
comparison against recent structured-output OCR systems. We read your ACM MM 2026 paper
“DTRNet: Dual Text-Radical Decoding for Handwritten Chinese Text Recognition with Faked
Character Detection” and found the radical branch particularly relevant.

The GitHub repository currently provides code and the Visual-C3 data link, but no trained
checkpoint. Would it be possible to share the checkpoint used for the paper (and the
config/tokenizer needed to run the radical branch), for non-commercial academic evaluation
only? We would be happy to sign any usage terms, keep the weights internal, and report
results under your preferred protocol.

If the full checkpoint cannot be shared, even a small set of per-character IDS predictions
on a sample would help us calibrate the comparison.

Thank you very much for your time.

Best regards,
[Name]
[Affiliation]
[Email]

---

## 模板 B：Lin et al.（无代码、无权重）

**Subject:** Request for the description-sequence model from your IVCNZ 2025 paper

Dear Dr. Wang,

We are working on open-vocabulary image-to-IDS recognition and are preparing a comparison
with published description-sequence generators. We read your IVCNZ 2025 paper
“Transformer-Based Approaches to Description Sequence Generation for Chinese Characters”
and would like to reproduce its sequence-generation setting.

Do you have model weights, tokenizer, and inference code that you could share for
non-commercial academic research? If the code is not available, would you be willing to
share the trained checkpoint or a sample of predictions, so that we can compare on the same
glyph images?

We are happy to follow any license or usage conditions, and to cite the paper in any
resulting work. If this request is better handled by Zheng-Yuan Lin or Li-Ling Hung, we
would be grateful if you could forward it.

Thank you very much.

Best regards,
[Name]
[Affiliation]
[Email]

---

## 模板 C：IDSpect（只有论文，无代码/权重）

**Subject:** Request for the expert IDS recognizer used in IDSpect

Dear Professor Chen,

We are studying open-vocabulary image-to-IDS recognition and read your paper
“Decompose Radicals, Then Reward: Fine-Grained Inspection for Accurate Chinese Text
Rendering” (arXiv:2609.37569). The expert IDS recognizer described in Section 3.2 is the
closest published model to our setting.

Would it be possible to share the recognizer checkpoint, IDS vocabulary, and inference code
for non-commercial academic evaluation? If the full model cannot be released, a
representative subset of IDSynth-1M or per-crop IDS predictions would still be very useful
for a fair comparison.

We will follow any usage terms you specify, keep the model internal, and cite the paper. We
are also happy to share our evaluation predictions and results with you before publication.

Thank you very much for your consideration.

Best regards,
[Name]
[Affiliation]
[Email]

---

## 发送建议

- 三封不要群发；每封单独发，正文里只谈对方那一篇。
- 附上自己的主页/Google Scholar 或机构邮箱，增加可信度。
- 明确“non-commercial academic evaluation”“keep weights internal”“cite the paper”。
- 如果两周没有回复，可以礼貌跟进一次；不要反复催。
- Lin 那封请 Wang 转发；DTRNet 三个地址一起发；IDSpect 只发 Chen，请他转给共同一作。
