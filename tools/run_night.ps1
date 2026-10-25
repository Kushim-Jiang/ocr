#!/usr/bin/env pwsh
# Overnight stage-1 run, part 2: resumed from epoch 2, keeping the FULL training set.
#
# Why the first attempt was stopped: at the end of epoch 2 the training-split
# top-4 hit rate reached 0.5550, which tripped --auto-stage2. Stage 2 trains only
# on the rows the candidate cache covers (3000), to keep the margin step
# affordable -- that would have replaced a 255k-row pass with a 31-batch pass and
# squandered the remaining 58 epochs. Epoch 2 had already reached EXT J 0.2300,
# so continuing stage 1 on all the data is worth far more than an early start on
# stage 2. The margin loss gets a controlled A/B tomorrow instead.
#
# Measured: 608 s of training per epoch over 255k samples plus ~90 s of
# evaluation every 2 epochs -> ~11.7 min/epoch. From 20:05 the 08:40 deadline
# leaves 775 min, so 58 epochs (56 of them remaining) ends near 07:00 with slack.
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

.venv\Scripts\python.exe -m tools.train_gen `
  --image-size 64 --embed-dim 256 --enc-depth 2 --dec-depth 3 --num-heads 8 `
  --batch-size 96 --lr 4e-4 --epochs 58 --workers 6 `
  --eval-every 2 --eval-samples 200 --beam 4 `
  --loss ce `
  --canon-labels `
  --seed 11 --run-name night1 --save-dir temp/gen `
  --resume temp/gen/night1_last.pt `
  --deadline 2026-10-26T08:40:00 `
  *> temp/gen/night1b.log
