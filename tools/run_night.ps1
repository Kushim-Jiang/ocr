#!/usr/bin/env pwsh
# Overnight stage-1 run. Launched detached so it survives the session.
#
# Budget: ~13 h from 19:35 to 08:40.  Measured 0.23 s/step at batch 96 on 64 px
# (2659 steps = 10.3 min per pass over the 255k-sample training set), plus ~1 min
# per epoch of amortised evaluation -> ~11.3 min/epoch, so 60 epochs ends near
# 07:00 and leaves an hour of slack.  --deadline is the hard stop regardless.
# _last.pt is written at every evaluation, so a crash costs at most 2 epochs.
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

New-Item -ItemType Directory -Force -Path temp\gen | Out-Null

.venv\Scripts\python.exe -m tools.train_gen `
  --image-size 64 --embed-dim 256 --enc-depth 2 --dec-depth 3 --num-heads 8 `
  --batch-size 96 --lr 4e-4 --epochs 60 --workers 6 `
  --eval-every 2 --eval-samples 200 --beam 4 `
  --loss ce `
  --auto-stage2 --stage2-topk 0.10 `
  --cand-k 4 --cand-diverse --cand-cache temp/gen/cands `
  --cand-refresh-rows 3000 --cand-refresh 2 `
  --canon-labels `
  --seed 11 --run-name night1 --save-dir temp/gen `
  --deadline 2026-10-26T08:40:00 `
  *> temp/gen/night1.log
