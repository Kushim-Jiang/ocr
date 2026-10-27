#!/usr/bin/env pwsh
# Run "s2k" phase 2: same 1024-token run, resumed, with target trimming on.
#
# What changed since phase 1 (temp/gen/s2k.log, epochs 1-2).  Every label is
# encoded to --max-seq-len = 96, but the mean IDS is ~14 tokens, so the decoder
# cross-attended to all 1024 memory tokens at 95 positions instead of ~14.
# `TrimCollate` now pads only to the longest sequence in the batch.  Measured
# 0.60 -> 0.34 s/step (40 samples), and it is numerically identical: pads sit
# after <EOS> behind a causal mask and pad_id is ignored by the loss.
# tests/test_gen_contract.py::test_trimmed_batch_leaves_real_logits_alone holds that.
#
# Why resume rather than restart.  Epochs 1-2 are unaffected by the padding:
# same data, same order, same gradients.  s2k at epoch 2 is Ext J 0.4500 /
# beam-4 0.6050, which is exactly where the 256-token model was at epoch 2, so
# nothing is wrong with the run -- it is just expensive.
#
# Rest of the configuration is unchanged from tools/run_s2k.ps1.
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

.venv\Scripts\python.exe -m tools.train_gen `
  --data-root data_hi --image-size 128 --patch-size 4 `
  --enc-stages 1 --enc-depths 6 --enc-width 256 --enc-window 8 `
  --embed-dim 256 --dec-depth 3 --num-heads 8 `
  --batch-size 40 --accum 2 --lr 4e-4 --epochs 28 --workers 6 `
  --eval-every 1 --eval-samples 200 --beam 4 `
  --loss ce `
  --canon-labels `
  --seed 11 --run-name s2k --save-dir temp/gen `
  --vocab temp/gen/s1_vocab.txt `
  --resume temp/gen/s2k_last.pt `
  --deadline 2026-10-27T09:00:00 `
  *> temp/gen/s2k2.log
