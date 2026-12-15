# The ICDAR 2027 paper

Target: **ICDAR 2027**, Kuala Lumpur, 18-22 August 2027. Springer LNCS, double blind,
17 pages all inclusive, abstract due 2027-02-26, full paper 2027-03-05, both 23:59 AoE.
The rules and the plan live in [checklist.md](checklist.md); the deadlines are not negotiable and
the CFP states there will be no extension.

The manuscript is a **survey** (image-to-IDS: tasks, output languages, data, methods,
evaluation), with the experiments of this repository as one measured case study. It replaced
the earlier system paper on 2026-12-10. Because the field is small, the survey covers every
system it found: Section 4 maps the families, Section 5 quotes the three research papers
verbatim and reads what each establishes, and Section 6 takes apart the three runnable
systems (GlyphStudio, han2ids, this study's) at the level of their vocabularies and decoders.

## Build

```powershell
powershell -File paper\build.ps1
```

Compiles `main.tex` with `latexmk` (pdflatex + bibtex). `main.tex` is ASCII-only on purpose so the
default build cannot break; the xelatex path for CJK is in the checklist.

## What is here

| File | Why |
| --- | --- |
| `main.tex` | the survey. Argument, system table, measurement table and evaluation protocol |
| `references.bib` | 16 entries; no citation is invented. The four system papers were checked against public records |
| `llncs.cls`, `splncs04.bst` | unmodified Springer files (LNCS class v2.1) |
| `lncs/` | the rest of Springer's `llncs2e.zip`, for reference: `samplepaper.tex`, `llncsdoc.pdf`, `fig1.eps`, `readme.txt`, `history.txt`. Not part of the build |
| `figures/` | generated figures. Render them with our own pipeline, do not draw them by hand |
| `checklist.md` | venue rules, dates, number table with provenance, claim hygiene, week-by-week plan |

## Two things that will silently ruin the submission

1. **The 17-page limit includes references.** A 19-page paper is desk-rejected without review.
2. **The IDC operators do not typeset as operators.** `⿰ ⿱ ⿸ ⿺` exist in the installed fonts but
   are drawn as dashed placeholder boxes. Use a rendered figure or plain words ("left-right",
   "above-below"); the details and the measurement are in [checklist.md](checklist.md).

## Before submitting

Anonymity sweep: no author names, no acknowledgements, own prior work cited in the third
person. The artifact footnote in the "this survey's system" subsection is a placeholder
("URL withheld for blind review"); the real repository URL sits in a `% ARTIFACT-URL`
comment next to it and must be restored at camera-ready. Keep it a placeholder until then.
