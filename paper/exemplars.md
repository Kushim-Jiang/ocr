# How papers in this community are actually written

Three exemplars read on 2026-11-19, plus the moves we should copy and the ones we should not.
This file is about *rhetoric and section order*, not about content; the content plan is in
`main.tex` and `checklist.md`.

## 1. P3 -- "Puzzle Pieces Picker", ICDAR 2024 (HUST / SCUT / Anyang)

The closest thing to our paper in this venue: a **dataset + method** hybrid on Chinese character
structure, accepted at ICDAR 2024. One of its authors (Lianwen Jin) is a program chair of ICDAR
2027, which is a fair proxy for what this committee likes.

Section order:

```
1 Introduction          domain problem -> two limitations of prior work -> the observation ->
                        the method in one sentence -> 3 contribution bullets (each with a number)
2 Related Work          two thematic paragraphs; the last one closes with "By contrast, ours ..."
3 The ACCP Dataset      its own section: a sources table (#categories, #samples per period),
                        why the existing datasets are not enough, availability URL
4 Method                4.1 step one, 4.2 step two; subheads are functional ("Preliminary.",
                        "Network Architecture.") rather than "3.1 Our Proposed Module"
5 Experiments           5.1 Implementation Details, 5.2 main experiment (a protocol paragraph
                        first, then the table), 5.3 Ablation, 5.4 Visualization
6 Conclusion
```

Three moves worth stealing:

1. **They defend the metric before using it.** "Given the intricate nature of ... which often
   demands extensive validation by experts and presents challenges in quantitatively assessing
   performance, we opted for an alternative evaluation approach." Then they define sample-wise
   and category-wise accuracy and say what each one is for. A paper whose contribution is a
   protocol must do this in the first paragraph of the protocol section.
2. **Contributions carry quantities.** "nearly 90,000 categories ... 7 periods ... over 340,000
   images". Not "a large-scale dataset".
3. **The ablation has a story, not a table dump.** They re-introduce one historical period at a
   time and show the accuracy climbing 0.02% -> 17.47%; the table is evidence for a narrative.

## 2. STAR, IJCNN 2023 -- the plain method paper

```
1 Introduction     ... 3 enumerated contributions ... + "The rest of this paper is organized
                   as follows" roadmap paragraph
2 Related Work
3 Proposed Method  3.1 encodings, 3.2 architecture and losses
4 Experiments      4.1 settings (datasets / architectures / optimizer), 4.2 results in three
                   settings, each table with an "improved ratio" row
5 Conclusion
```

This is the default shape of a Chinese-character-recognition paper in this community, and it is
the shape we should **not** copy: our model is a standard encoder--decoder and would read as thin
under this template, while our actual contribution (what to measure) would be buried in §4.

## 3. "From Global Alignment to Local Grounding" (arXiv 2610.09449, Oct 2026) -- the nearest competitor

Zero-shot Chinese character recognition where **IDS is the alignment structure**: a spatial-aware
IDS representation (tree-position plus radical geometry) gives prototypes for retrieval, and a
radical-verification module re-ranks candidates. The output is a character from a closed inventory;
the headline is 83.06% top-1 on ICDAR2013 with 2,755 seen classes.

This is exactly the line our related work must separate from: they use IDS as an *intermediate
representation* to improve classification, we **emit** the IDS and evaluate the description
itself. If a reviewer thinks we are doing their task, the paper is dead; one paragraph in §2 has
to make the difference structural, not incremental.

## 4. Recommended shape for us

We are neither a method paper nor a dataset paper. We are: **a task reframing, a system that
demonstrates it, and a protocol that makes the demonstration checkable.** That third part is the
contribution, so it gets its own section *before* the results.

```
1 Introduction                    2.0 p   problem: the output inventory is closed; 3 glyphs
                                          (coded / variant / uncoded); 3 contributions
2 Related Work                    1.5 p   3 paragraphs, last one closes with "By contrast, we
                                          evaluate the description, not the name"
3 Data and Rendering              2.3 p   like P3's dataset section: one table of corpora,
                                          layout, frequency sampling, counterfactuals
4 Model                           1.5 p   deliberately short -- the model is not the claim
5 Evaluation Protocol             2.0 p   the metric defence, then five checks
6 Results                         3.0 p   main table -> reachability -> arrangement -> open
                                          vocabulary -> cost
7 Discussion                      1.2 p   three caveats + what the protocol cannot see
8 Conclusion                      0.3 p
```

## 5. Concrete moves

- **Open every section with the question it answers**, and close it with one sentence of "so what".
  Both exemplars do this; it is what makes a 17-page paper readable.
- **Put a number in every contribution bullet** that has one: 4,298 characters, 4,405 rows, 380
  tokens, 23.7% unreachable, 78,922 annotated glyphs.
- **State the negative results.** "Four levers we bought and measured negative" is a paragraph
  reviewers trust; a paper that only reports wins reads as a press release.
- **Defend the protocol once, in its own section, in the reviewer's language**: a single accuracy
  number cannot distinguish reading the shape, reading the parts, having seen the character, and
  having an alphabet that can write the answer.
- **Write the comparison table's caption as a paragraph.** The external system's `vs_ids` ceiling
  (0.7551, one-level output) belongs in the caption or the sentence above the table, never left
  for the reader to infer.
- **Do not write a roadmap paragraph** ("The rest of this paper is organized as follows"). It costs
  five lines and ICDAR reviewers do not need it.
- **Do not write "to the best of our knowledge, the first"** unless we can defend it. P3 can; we
  cannot, because decomposition-based readers already exist.

## 6. The three hard spots, phrased the way this community accepts

1. *Our `vs_ids` beats theirs but our `vs_char` loses.* Write it as a **language** result: their
   alphabet writes one level from 3,176 parts and is capped at 0.7551, so 0.8883 against 0.7432
   measures reach. Then say plainly that recognition is 3.0 points behind and the cause is
   unestablished. A reviewer who sees the caveat trusts the other columns.
2. *Exposure is unknown for the external system.* Turn it into a methodological rule instead of an
   apology: "for every system we report whether the evaluation characters could have been in its
   training data, and on what evidence; where the training list is not public we write unknown."
   That is a contribution, not a weakness.
3. *Our zero-shot claim is about our own pipeline.* Give all three pieces of evidence at once
   (filter, file-name intersection of 0, scope coverage) in one footnoted paragraph, then never
   mention it again.

## Sources

- P3: https://arxiv.org/abs/2406.03019 (ICDAR 2024; Springer LNCS proceedings)
- STAR: https://arxiv.org/abs/2210.08490 (IJCNN 2023)
- Radical verification: https://arxiv.org/abs/2610.09449 (Oct 2026, nearest competitor)
