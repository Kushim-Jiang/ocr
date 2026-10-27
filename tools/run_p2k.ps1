#!/usr/bin/env pwsh
# Experiment "p2k": 1024 tokens with 2x2-pixel patches instead of 4x4.
#
# The question this answers.  s2k (1024 tokens, 128 px, patch 4) is the best
# model at full-holdout raw Ext J 0.6518, but it changed TWO things relative to
# s1 (256 tokens, 64 px, patch 4): four times the tokens AND sixteen times the
# pixels per patch (4x4 px vs 1x1 px of the same source).  So its +9.6 points
# cannot be attributed, and every "push the token count further" plan rests on
# an unattributed result.  The report's section 9.3 lists this as priority 2.
#
# The design.  Hold the token count at 1024 and shrink the patch:
#
#   s2k   128 px, patch 4   32x32 = 1024 tokens   4x4 = 16 px per patch
#   p2k    64 px, patch 2   32x32 = 1024 tokens   2x2 =  4 px per patch
#
# Both read the same 384 px source in data_hi/, so the only difference is how
# many pixels each token sees.  The attention window keeps its meaning too: ws 8
# spans 8 patches, which is 8*4/128 = 1/4 of the glyph for s2k and 8*2/64 = 1/4
# for p2k, i.e. the receptive field relative to the character is identical.
# Same encoder depth (6), width 256, decoder 3x256/8 heads, loss, labels, seed.
#
# Prediction.  If the token count is the lever, p2k lands near s2k's 0.6518 and
# 4 px per patch is enough -- then more tokens is the cheap direction.  If the
# pixels are the lever, p2k lands near s1's 0.5557 and the gain was image detail,
# not cross-attention positions -- then the next step is resolution, not tokens.
#
# Cost, measured (temp/probe_p2.py, batch 40, this card): 8.03 ms/sample,
# 5380 MiB peak, ~34 min/epoch.  Batch 48 measured the same speed at 6435 MiB,
# so 40 is kept to leave room for beam-4 evaluation.
#
# Why 16 epochs and not s2k's 28.  So the cosine schedule completes and the
# endpoint is comparable to s2k_best rather than a mid-schedule snapshot.
# s2k had flattened by epoch 19 (0.7900 trainer-convention) and only drifted to
# 0.7950 by 26, so 16 annealed epochs is a fair read on the same plateau.  The
# epoch-count mismatch is recorded as a caveat in the report.
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

.venv\Scripts\python.exe -m tools.train_gen `
  --data-root data_hi --image-size 64 --patch-size 2 `
  --enc-stages 1 --enc-depths 6 --enc-width 256 --enc-window 8 `
  --embed-dim 256 --dec-depth 3 --num-heads 8 `
  --batch-size 40 --accum 2 --lr 4e-4 --epochs 16 --workers 6 `
  --eval-every 1 --eval-samples 200 --beam 4 `
  --loss ce `
  --canon-labels `
  --seed 11 --run-name p2k --save-dir temp/gen `
  --vocab temp/gen/s1_vocab.txt `
  --deadline 2026-10-28T09:00:00 `
  *> temp/gen/p2k.log
