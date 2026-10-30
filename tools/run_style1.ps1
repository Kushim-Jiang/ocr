#!/usr/bin/env pwsh
# "style1": fine-tune `s2k_best` on a style-rebalanced sample of the same data.
#
# Why.  Ext J is 22.5% `V` + 20.5% `B` renders; the training corpus is 5.3% +
# 1.3%.  The model is 10-15 points worse on exactly those two families, on seen
# characters as well as unseen ones (`temp/style_diag.py`), so the residual error
# is a style prior, not character difficulty.  `--style-balance` reweights the
# sampler toward the holdout mix (clipped, so J/P/H keep 30% of their mass and no
# family can be repeated more than `--style-hi` times).
#
# Everything else is `s2k` unchanged, including "no --enc-pos": `pos1` showed the
# position fix changes nothing measurable on Ext J (either 0.7160 vs 0.7262), so
# this run must isolate the one variable under test.
#
# Four epochs at lr 1e-4 from `s2k_best`, not 20 from scratch: it is an
# experiment, and a 16-hour run is too expensive to spend on a hypothesis that
# has not been shown to move the number.
param(
    [string]$Deadline = "2026-10-31T12:00:00",
    [int]$Epochs = 4,
    [string]$RunName = "style1",
    [double]$StyleHi = 8.0,
    [switch]$NoStyleBalance
)
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$dl = [datetime]::Parse($Deadline)
$log = "temp\gen\$RunName.log"
$last = "temp/gen/${RunName}_last.pt"
$attempt = 0

while ((Get-Date) -lt $dl) {
    $attempt++
    Add-Content -Path $log -Value "`n=== watchdog attempt $attempt at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

    $targs = @(
        "-m", "tools.train_gen",
        "--data-root", "data_hi", "--image-size", "128", "--patch-size", "4",
        "--enc-stages", "1", "--enc-depths", "6", "--enc-width", "256",
        "--enc-window", "8",
        "--embed-dim", "256", "--dec-depth", "3", "--num-heads", "8",
        "--batch-size", "40", "--accum", "2", "--lr", "1e-4",
        "--epochs", "$Epochs", "--workers", "6",
        "--eval-every", "1", "--eval-samples", "200", "--beam", "4",
        "--loss", "ce", "--canon-labels",
        "--seed", "11", "--run-name", $RunName, "--save-dir", "temp/gen",
        "--vocab", "temp/gen/s1_vocab.txt",
        "--deadline", $Deadline
    )
    if (-not $NoStyleBalance) {
        # Same run without this flag is the control: the extra epochs alone are
        # an alternative explanation for any gain.
        $targs += @("--style-balance", "--style-hi", "$StyleHi")
    }
    if (Test-Path $last) {
        $targs += @("--resume", $last)
    } else {
        $targs += @("--init-from", "temp/gen/s2k_best.pt")
    }

    & .venv\Scripts\python.exe @targs *>> $log
    $code = $LASTEXITCODE
    Add-Content -Path $log -Value "=== attempt $attempt exited $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

    if ($code -eq 0) { break }
    Start-Sleep -Seconds 20
}
