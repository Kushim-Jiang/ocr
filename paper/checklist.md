# ICDAR 2027 submission checklist

> **2026-12-10**: the manuscript was converted to a survey (image-to-IDS: tasks, output
> languages, data, methods, evaluation). The venue rules and the number table below still
> apply; the page budget and the "open decisions" predate the pivot.

Everything here was read off the official sources on 2026-11-19; the URLs are at the bottom.
Re-check the deadlines before submitting -- this file is a convenience, the CFP is the truth.

## How much text actually fits (measured, not estimated)

Measured on this machine by compiling a 1,809-word block in this exact class: LNCS sets
**45 lines per page** and a full dense page holds **610-615 words**. So:

- 17 pages of pure text = **~10,400 words**.
- Subtract references (a 40-entry LNCS bibliography is ~1.2 pages) and the figures/tables below.
- Realistic prose budget: **~8,500-9,000 words** (roughly 1.4 x 10^4 Chinese characters, if you
  are drafting in Chinese first).

That is roughly **twice a CVPR/ICCV paper's body** (8 pages incl. figures), and more than
AAAI (7+2) or IJCNN (6-8 IEEE double column). The scarce resource is not words, it is analysis
that survives review.

Suggested budget for this paper, in pages (17 total):

| Part | Pages | Words |
| --- | --- | --- |
| Abstract | 0.4 | 250 |
| 1 Introduction | 2.0 | 1,200 |
| 2 Related work | 1.5 | 900 |
| 3 Task, data, rendering | 2.3 | 1,400 |
| 4 Model | 1.5 | 900 |
| 5 Protocol | 1.8 | 1,100 |
| 6 Results | 3.0 | 1,800 |
| 7 Discussion | 1.2 | 700 |
| 8 Conclusion | 0.3 | 200 |
| figures (5, half-column) | 1.8 | -- |
| tables (3) | 0.8 | -- |
| references (~45) | 1.5 | -- |
| **total** | **17.0** | **~8,450** |

A figure costs about a third of a page; if the results need six figures, cut 200 words elsewhere.
Do not let references exceed 2 pages -- that is 60+ entries and a bibliography nobody reads.

## Venue

- 21st International Conference on Document Analysis and Recognition, **Kuala Lumpur, Malaysia**,
  2027-08-18 to 08-22, **in person** (the CFP says so explicitly).
- Proceedings: **Springer LNCS**. Template: `llncs.cls` (v2.1, the copy in `paper/`).
- Submission system: **Microsoft CMT**. Review: **double blind**, with a rebuttal phase.
- Awards: best paper, best student paper, best poster, best industry paper.

## Hard rules

| Rule | Detail |
| --- | --- |
| Page limit | **17 pages maximum, all inclusive** -- figures *and* references count |
| Format | Springer LNCS (`llncs.cls`), no page-limit exceptions |
| Anonymity | no author names, affiliations or acknowledgements; cite own work in the third person |
| Author list | final at submission; no changes afterwards |
| Dual submission | prohibited to any other venue in parallel |
| Desk rejection | page limit, format or anonymity violations are rejected **without review** |
| Preprints | arXiv allowed; GitHub/data links allowed; reviewers are told not to search for identity |

## Dates (23:59 AoE, i.e. UTC-12; the CFP says "strict" and "no extension")

| Event | Date |
| --- | --- |
| Abstract | **2027-02-26** |
| Full paper | **2027-03-05** |
| Reviews to authors | 2027-04-20 |
| Rebuttal | 2027-04-27 |
| Notification | 2027-05-15 |
| Camera-ready | 2027-06-05 |

The IJDAR journal track closed on 2026-11-15, four days before this file was written, and was not
extended. It is not an option for this cycle; the conference track is.

## Topics we are hitting (from the CFP's list)

Text and symbol recognition; graphics recognition; document synthesis; text/document image
generation; gold-standard benchmarks and datasets; historical document analysis. The last two are
why the protocol section is not an afterthought: ICDAR reviews dataset/benchmark papers as first
class, which is where our contribution is strongest.

## Directory

```
paper/
  main.tex        the paper (ASCII, builds with pdflatex)
  references.bib   16 verified entries (survey)
  figures/        generated figures (currently empty)
  llncs.cls       LNCS class (v2.1)  \
  splncs04.bst    LNCS BibTeX style    > from llncs2e.zip, unmodified
  lncs/           the rest of the zip: samplepaper.tex, llncsdoc.pdf, fig1.eps, readme, history
  build.ps1       build wrapper
  checklist.md    this file
```

The zip came from Springer's CMS
(`resource-cms.springernature.com/.../19238648/data/v8`, 317,522 bytes, contents: `llncs.cls`,
`splncs04.bst`, `samplepaper.tex`, `llncsdoc.pdf`, `fig1.eps`, `readme.txt`, `history.txt`).
`lncs/llncsdoc.pdf` is the class documentation -- read it before fighting the class.

## Build

```powershell
# ASCII path (what main.tex is written for)
powershell -File paper\build.ps1

# clean
powershell -File paper\build.ps1 -Clean
```

`pdflatex` needs no optional packages beyond what `main.tex` loads. If MiKTeX asks to install a
package, allow it; `latexmk` runs pdflatex + bibtex as many times as needed.

### When the text needs Chinese characters

`main.tex` is ASCII only so the default build cannot break. If a paragraph needs CJK (a character
in a caption, say), use the xelatex path instead of pasting CJK into a pdflatex file:

```latex
% preamble
\usepackage{fontspec}
\usepackage{xeCJK}
\setCJKmainfont{SimSun}
% then:  xelatex -interaction=nonstopmode main.tex
```

Measured on this machine: `xelatex` + `xeCJK` + `SimSun` sets Chinese text correctly, no missing
glyphs in the log.

### The IDC operators are a trap (measured)

`⿰ ⿱ ⿸ ⿺ ⿻ ⿲` all exist in SimSun, Microsoft YaHei, DengXian, Noto Sans/Serif SC and Code2000 --
but what those fonts draw for them is a **dashed placeholder box**, not a usable operator symbol.
Rendered at 200 dpi in a LNCS page they read as tofu and will look like a broken submission.

So: **do not put IDC characters inline in the paper.** Two substitutes, both better anyway:

1. A **figure per example**, rendered by our own pipeline (`ids2img`), showing the composed glyph
   with the parts labelled -- this is what an ICDAR reader wants to see, and it shows the data we
   actually generate.
2. **Words** in running text: "left--right", "above--below", "surround", and a table of operator
   names with their Unicode code points where the exact characters matter.

A third option (mapping the operators to a font that draws line art, e.g. BabelStone Han / HanaMin)
requires a font we do not have installed. Do not spend time on it; option 1 is stronger.

## Numbers: single source of truth

Do not retype these; each has a tool behind it (see `README.md` at the repository root).

| Quantity | Value | Where it comes from |
| --- | --- | --- |
| Holdout rows / characters | 4,405 rows / 4,298 chars, Ext J | `data_codecharts/labels_extj.jsonl` |
| Our `vs_char` / `vs_ids` (zero-shot) | 0.9344 / 0.8883 | `tools/eval_vs.py --n 0` on `vitnest2_best` |
| Our `vs_char` / `vs_ids` (exposed, diagnostic) | 0.9700 / 0.9798 | `vitexp_best`, not a headline number |
| External description system | 0.9646 / 0.7432, ceiling 0.7551 | independent third party; training list not public |
| External closed-inventory head | 0.9982 / 0.9734 | 101,997-way classifier, in inventory |
| Open-vocabulary prior system | 0.8658 / 0.6708 (v0.13, \<zitools\>, beam 5) | its released checkpoint; Ext J held out by its trainer; v0.8 ties at 0.8636 / 0.6704 |
| Unreachable labels before vocab fix | 23.7%, round-trip 77% -> 100% | `tools/build_vocab_primitives.py`, HISTORY 5.42 |
| Arrangement readout (`keeps`) | ours 0.000 (orig 0.8833), external 0.000 (orig 0.8000) | `tools/structure_readout.py` |
| Open-vocabulary probe | 0.8000 ours vs 0.3800 external | `tools/open_vocab_probe.py` |
| Latency, single image | 19.4 ms beam 1 / 29.2 ms beam 4 vs 46.5 ms | `tools/bench_inference.py` |

## Claim hygiene (the three caveats that must appear in the paper)

1. GlyphStudio writes **lv1 only**, from a 3,176-part alphabet, so its `vs_ids` is capped at
   0.7551. Our +14.5 points over it (0.8883 vs 0.7432) and +21.8 over han2ids v0.13
   (0.8883 vs 0.6708) measure **expressive reach**, not recognition quality. Say so; claiming
   a recognition win here would be dishonest and an ICDAR reviewer who knows the field will notice.
2. The external system's **training list is not public**. Our `vs_char` is 3.0 points *below* it and
   the cause is **unknown**. Never write "it saw the holdout" -- that was a wrong inference in a
   previous internal note (`docs/2026-11-19-glyphstudio-provenance.md` records the correction).
3. Our own zero-shot claim is a statement about our pipeline: an `is_extj` filter plus a file-name
   intersection of 0. Report both, and also report scope coverage -- a label the alphabet cannot
   write is not a model failure (`tools/scope_coverage.py`).

## Open decisions (settle before writing prose)

- [x] Title: settled as "Reading Glyphs as Descriptions: A Survey of Image-to-IDS for Chinese Characters" (survey pivot, 2026-12-10).
- [ ] Is the 23.7% reachability result a contribution bullet or the paper's central anecdote?
- [ ] Do we include latency? It is a real result but competes for pages against analysis.
- [ ] Which single experiment fills Figure 1: a glyph without a code point, or the part-bag counterfactual?
- [ ] Anonymised artifact: what exactly is linked at submission (code snapshot? corpus sample?).

## Plan to 2027-03-05

| Week | Work |
| --- | --- |
| 11-19 .. 11-26 | thesis in one sentence; related-work reading from `docs/2026-11-16-image-to-ids-survey.md`; bibliography entries verified |
| 11-27 .. 12-11 | sections 3-4 drafted (data, renderer, model); figures 1-2 rendered by our pipeline |
| 12-12 .. 12-31 | protocol section + results tables from real tool output, not from memory |
| 01-01 .. 01-20 | full draft, 17-page limit check, all numbers re-run in one battery (`tools/run_final_battery.ps1`) |
| 01-21 .. 02-12 | internal review, cut to 15 pages for slack, anonymity sweep |
| 02-13 .. 02-26 | abstract (02-26) + CMT metadata, author list frozen |
| 02-27 .. 03-05 | final read, PDF/a check, submit before 03-05 AoE |

## Sources

- Call for papers: https://icdar2027.org/call-for-papers
- Important dates: https://icdar2027.org/important-dates
- Conference home: https://icdar2027.org/
- LNCS template: https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines
