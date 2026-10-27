#!/usr/bin/env pwsh
# Run "pos1": the s2k architecture plus an absolute 2-D position on every memory token.
#
# The defect this fixes, measured not guessed.  With no positional term the
# encoder output is invariant AS A MULTISET, because:
#   - the patch projection is a non-overlapping Conv2d (no position in it),
#   - the only other positional signal is a *within-window* relative bias,
#   - the decoder's cross-attention is a set function over memory.
# Three probes on s2k_best (temp/position_probe.py, temp/position_blind.py):
#   reversing the 1024 memory rows        -> identical logits, max|diff| 3.8e-06
#   randomly permuting them               -> identical logits, max|diff| 4.3e-06
#   one mark at patch (2,2) vs (10,10)    -> memory multisets identical, gap 0.0
#   one mark at (0,0) vs (24,24)          -> identical, gap 0.0 -> SAME IDS
# So two images that differ only in where the ink sits are the same input to this
# model.  For an ideograph that is exactly the distinction ⿰ vs ⍁ turns on.  What
# the model still has is local arrangement inside each 32x32 px window (1/4 of a
# 128 px glyph), which is why it scores 0.65 rather than 0.
#
# The fix is one parameter, added inside the encoder so that every caller --
# eval_split, eval_gen, eval_all, the probes -- gets it without changes:
#   out = out + pos[0, :N]        pos: (1, 32*32, 256), learned, std 0.02
# 262k new parameters on an 8.1M model.  Because the decoder is a set function,
# tagging each token with where it is IS the whole fix; the token order still must
# not matter, and does not.
#
# Everything else is held identical to s2k on purpose, so any difference is
# attributable to position:
#   data_hi / 128 px / patch 4 / 1 stage / depths (6,) / width 256 / window 8
#   decoder 3 x 256, 8 heads / ce / canon-labels / seed 11 / batch 40 x accum 2
#
# 20 epochs rather than s2k's 28, so it finishes before 09:00 (measured 36 min per
# epoch; 20 x 36 = 12 h).  The schedule anneals completely, which is the state
# s2k_best was compared at.
#
# Measured cost of the added parameter: none detectable (a per-token add).
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

.venv\Scripts\python.exe -m tools.train_gen `
  --data-root data_hi --image-size 128 --patch-size 4 `
  --enc-stages 1 --enc-depths 6 --enc-width 256 --enc-window 8 --enc-pos `
  --embed-dim 256 --dec-depth 3 --num-heads 8 `
  --batch-size 40 --accum 2 --lr 4e-4 --epochs 20 --workers 6 `
  --eval-every 1 --eval-samples 200 --beam 4 `
  --loss ce `
  --canon-labels `
  --seed 11 --run-name pos1 --save-dir temp/gen `
  --vocab temp/gen/s1_vocab.txt `
  --deadline 2026-10-28T09:00:00 `
  *> temp/gen/pos1.log
