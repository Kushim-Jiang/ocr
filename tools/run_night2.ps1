#!/usr/bin/env pwsh
# Overnight plan, 2026-10-26 13:20 -> 2026-10-27 09:00.
#
# Established this afternoon, all measured on this machine:
#
#   memory tokens   epochs to reach Ext J ~0.60   params
#   4  (4 stages)   58                            52.5M
#   16 (3 stages)   ~13                           25.0M
#   256 (1 stage)   4 (0.6050 at epoch 4)          8.1M
#
# Memory token count is the dominant lever; capacity and loss tweaks are not. So
# both phases push token count, and nothing else.
#
# Phase A -- finish the 256-token curve.  s1 sits at epoch 4 with Ext J 0.6050 and
# beam-4 0.7900.  Its slope is still steep, and we do not yet know where 256 tokens
# saturates, so it gets until 18:00 (~19 more epochs at 15 min/epoch measured).
#
# Phase B -- 1024 tokens, the next factor of four.  128 px with patch 4 gives
# 32x32 = 1024 tokens.  The same token count is reachable at 64 px with patch 2,
# but at equal model cost 128 px puts four times as many pixels inside every patch,
# so it is strictly more informative and costs no more compute.  data_hi/ already
# holds 384x384 renders of every training image, so 128 px needs no re-render.
#
# Measured, batch 40, ms/sample and peak VRAM (8 GB card):
#   1024 tok (6,) w256   8.26 ms   peak 5719 MiB
#   1024 tok (4,) w256   6.00 ms   peak 5045 MiB
#   1024 tok (4,) w192   4.72 ms   peak 4159 MiB
# Batch 64 measured 9088 MiB peak, i.e. past the 8188 MiB physical card, so it
# thrashes through shared memory and is 5x slower per sample.  Phase B therefore
# uses batch 40 with --accum 2 (effective 80) to leave ~2.4 GB for beam-search
# evaluation, which is what would otherwise OOM an unattended run.
#
# Depth (6,) and width 256 are held identical to phase A so the only difference
# between the two runs is the token count.  lr, decoder depth, label set, seed and
# the equivalence-class metric are held identical for the same reason.
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".venv\Scripts\python.exe"

function Note($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg"
    Write-Host $line
    Add-Content -Path temp\gen\chain.log -Value $line -Encoding utf8
}

Note "=== chain start ==="

# ---- Phase A: 256 tokens, resume s1 up to 18:00 -------------------------------
$cmdA = "$py -m tools.train_gen --image-size 64 --enc-stages 1 --enc-depths 6 " +
        "--enc-width 256 --embed-dim 256 --dec-depth 3 --num-heads 8 " +
        "--batch-size 96 --lr 4e-4 --epochs 70 --workers 6 " +
        "--eval-every 2 --eval-samples 200 --beam 4 --loss ce --canon-labels " +
        "--seed 11 --run-name s1 --save-dir temp/gen " +
        "--resume temp/gen/s1_last.pt --deadline 2026-10-26T18:00:00"
Note "phase A start (resume s1 @ epoch 4, 256 tokens)"
cmd /c "$cmdA > temp\gen\s1b.log 2>&1"
Note "phase A exit code $LASTEXITCODE"

# ---- Phase B: 1024 tokens at 128 px, until 09:00 ------------------------------
$cmdB = "$py -m tools.train_gen --data-root data_hi --image-size 128 --patch-size 4 " +
        "--enc-stages 1 --enc-depths 6 --enc-width 256 --embed-dim 256 --dec-depth 3 --num-heads 8 " +
        "--batch-size 40 --accum 2 --lr 4e-4 --epochs 30 --workers 6 " +
        "--eval-every 2 --eval-samples 200 --beam 4 --loss ce --canon-labels " +
        "--seed 11 --run-name s2k --save-dir temp/gen --deadline 2026-10-27T09:00:00"
Note "phase B start (1024 tokens, 128px)"
cmd /c "$cmdB > temp\gen\s2k.log 2>&1"
Note "phase B exit code $LASTEXITCODE"

Note "=== chain done ==="
