#!/usr/bin/env pwsh
# Stage 1, experiment "s1": 256 memory tokens instead of 16.
#
# What this isolates.  s3 (--enc-stages 3) reached Ext J 0.5900 in 12 epochs, where
# the four-stage model needed 58 epochs for 0.6120, so the number of spatial tokens
# the decoder can cross-attend to is the strongest lever found so far.  One stage at
# 64 px keeps the 16x16 patch grid all the way to the decoder: 256 tokens, not 16.
#
# Two knobs had to be un-broken first.  --enc-depth was accepted and silently
# ignored (the encoder always ran its built-in pyramid), and there was no encoder
# width option at all, so removing the pyramid also removed the layers that used to
# widen the representation from 128 to 512/1024.  Both are real now; see HISTORY 5.14.
#
# Measured on the RTX 4060 Ti, batch 96, ms per sample through the model:
#   s3  (2,2,6) w128  e256 d3   16 tokens  25.0M  3.48 ms   <- baseline
#   s1  (10,)   w128  e256 d3  256 tokens   5.3M  4.42 ms   (too thin: 1/5 the params)
#   s1  (10,)   w192  e256 d3  256 tokens   7.8M  6.32 ms
#   s1  (6,)    w256  e256 d3  256 tokens   8.1M  5.52 ms   <- this run
#   s1  (8,)    w256  e256 d3  256 tokens   9.7M  6.94 ms
#   s2  (4,4)   128 px         256 tokens  17.6M 11.50 ms   (pixels only, 3.1x)
# A 128 px / two-stage variant reaches the same 256 tokens for 3.1x the cost and
# buys nothing but larger pixels, so it is deliberately not the first attempt.
#
# Why not the thinner end: s3 cannot fit even the TRAINING set (fit 0.82), so the
# limit is optimisation/capacity rather than overfitting, and the flat encoder keeps
# real width (256) instead of staying at the hard-coded 128.
#
# s3 epoch = 437 s, so expect ~700 s per epoch here; 70 epochs plus an evaluation
# every second epoch ends before the 09:00 deadline.
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

.venv\Scripts\python.exe -m tools.train_gen `
  --image-size 64 --enc-stages 1 --enc-depths 6 --enc-width 256 --embed-dim 256 --dec-depth 3 --num-heads 8 `
  --batch-size 96 --lr 4e-4 --epochs 70 --workers 6 `
  --eval-every 2 --eval-samples 200 --beam 4 `
  --loss ce `
  --canon-labels `
  --seed 11 --run-name s1 --save-dir temp/gen `
  --deadline 2026-10-27T09:00:00 `
  *> temp/gen/s1.log
