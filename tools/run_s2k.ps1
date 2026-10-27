#!/usr/bin/env pwsh
# Run "s2k": 1024 memory tokens instead of 256, from scratch.
#
# Why this and nothing else.  The only lever that has survived a controlled
# comparison is the number of spatial positions the decoder can cross-attend to
# (train report §6.2): 4 tokens needed 58 epochs to reach Ext J ~0.60, 16 tokens
# ~13 epochs, 256 tokens 4 epochs.  So this run multiplies the token count by
# four and changes nothing else -- same encoder depth (6), width 256, decoder
# 3x256/8 heads, same loss (ce), same canonicalised labels, same seed, same
# evaluation loop.
#
# Why 128 px and patch 4, not 64 px and patch 2.  Both give a 32x32 grid and an
# identical encoder/decoder cost (window attention is linear in the token count),
# but patch 4 at 128 px puts four times as many pixels inside every patch, so the
# input is strictly more informative for the same compute.  data_hi/ already
# holds 384x384 renders of every image, so nothing has to be re-rendered.
#
# Why batch 40 x accum 2.  Measured on this card (temp/probe_tokens.py):
#   1024 tok  B=40   8.63 ms/sample  peak 5710 MiB   <- this run
#   1024 tok  B=48  10.06 ms/sample  peak 6828 MiB
#   1600 tok  B=32  20.47 ms/sample  peak 7051 MiB   (already thinning the margin)
#   2304 tok  B=24  72.92 ms/sample  peak 7571 MiB   (5.4x worse: shared memory)
#   2304 tok  B=32 157.78 ms/sample  peak 10056 MiB  (past the physical 8188 MiB)
# Batch 48 leaves too little room for the beam-4 evaluation, which allocates on
# top of the training peak; accumulation keeps the effective batch at 80 without
# it.  1024 tokens at 8.63 ms/sample is ~37 min/epoch, so 30 epochs ends at the
# 09:00 deadline with the cosine schedule fully annealed.
#
# Why not a warm start from s1.  Tempting -- no parameter depends on the grid, so
# s1's weights load into this model with 0 missing / 0 unexpected tensors -- but
# measured zero-shot on 96 Ext J images it scores 0.0000 at both top-1 and
# beam-4, i.e. the decoder's cross-attention is bound to the grid it was trained
# on.  A warm start would therefore be an unvalidated trick on top of the one
# experiment that matters, so this run starts from scratch and stays comparable
# to the 256-token curve in the training report.
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

.venv\Scripts\python.exe -m tools.train_gen `
  --data-root data_hi --image-size 128 --patch-size 4 `
  --enc-stages 1 --enc-depths 6 --enc-width 256 `
  --embed-dim 256 --dec-depth 3 --num-heads 8 `
  --batch-size 40 --accum 2 --lr 4e-4 --epochs 30 --workers 6 `
  --eval-every 1 --eval-samples 200 --beam 4 `
  --loss ce `
  --canon-labels `
  --seed 11 --run-name s2k --save-dir temp/gen `
  --vocab temp/gen/s1_vocab.txt `
  --deadline 2026-10-27T09:00:00 `
  *> temp/gen/s2k.log
