# The ICDAR 2027 paper

Target: **ICDAR 2027**, Kuala Lumpur, 18-22 August 2027. Springer LNCS, double blind,
17 pages all inclusive, abstract due 2027-02-26, full paper 2027-03-05, both 23:59 AoE.
The rules and the plan live in [checklist.md](checklist.md); the deadlines are not negotiable and
the CFP states there will be no extension.

## Build

```powershell
powershell -File paper\build.ps1
```

Compiles `main.tex` with `latexmk` (pdflatex + bibtex). `main.tex` is ASCII-only on purpose so the
default build cannot break; the xelatex path for CJK is in the checklist.

## What is here

| File | Why |
| --- | --- |
| `main.tex` | the paper. The skeleton carries the argument and the verified numbers; every prose gap is a red `\todo` |
| `references.bib` | **empty on purpose.** No citation may be invented; the note inside lists what to add and in what order |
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

Anonymity sweep: no author names, no acknowledgements, no repository URL, and own prior work cited
in the third person. `main.tex` currently says "Anonymous submission" and has no identifying link --
keep it that way until camera-ready.
