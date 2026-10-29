#!/usr/bin/env pwsh
# Run "pos1" with a restart watchdog: the s2k architecture plus --enc-pos.
#
# Why a watchdog.  The first attempt (tools/run_pos1.ps1) died silently during
# epoch 2: the log stops mid-epoch with no traceback, the GPU went idle, and the
# event log has nothing.  System RAM was fine (11.9 GB free of 31.7) and the GPU
# had 1.4 GB headroom, so it was not an OOM; it looks like the process was killed
# externally.  A 12-hour run that can vanish at any moment needs to resume itself.
#
# The trainer exits 0 both when it finishes --epochs and when it stops at
# --deadline, and non-zero when it is killed, so "non-zero and before the
# deadline" is exactly the restart condition.  Each restart resumes from
# *_last.pt, which is written at every evaluation, so at most one epoch is lost.
#
# The experiment itself is unchanged from tools/run_pos1.ps1: same s2k config plus
# --enc-pos, documented there and in section 4.6 of the training report.
param(
    [string]$Deadline = "2026-10-30T12:00:00",
    [int]$Epochs = 20,
    [string]$RunName = "pos1",
    [string]$Resume = "temp/gen/pos1_last.pt"
)
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$deadlineDt = [datetime]::Parse($Deadline)
$log = "temp\gen\$RunName.log"
$attempt = 0

while ((Get-Date) -lt $deadlineDt) {
    $attempt++
    Add-Content -Path $log -Value "`n=== watchdog attempt $attempt at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

    $targs = @(
        "-m", "tools.train_gen",
        "--data-root", "data_hi", "--image-size", "128", "--patch-size", "4",
        "--enc-stages", "1", "--enc-depths", "6", "--enc-width", "256",
        "--enc-window", "8", "--enc-pos",
        "--embed-dim", "256", "--dec-depth", "3", "--num-heads", "8",
        "--batch-size", "40", "--accum", "2", "--lr", "4e-4",
        "--epochs", "$Epochs", "--workers", "6",
        "--eval-every", "1", "--eval-samples", "200", "--beam", "4",
        "--loss", "ce", "--canon-labels",
        "--seed", "11", "--run-name", $RunName, "--save-dir", "temp/gen",
        "--vocab", "temp/gen/s1_vocab.txt",
        "--deadline", $Deadline
    )
    if (Test-Path $Resume) { $targs += @("--resume", $Resume) }

    & .venv\Scripts\python.exe @targs *>> $log
    $code = $LASTEXITCODE
    Add-Content -Path $log -Value "=== attempt $attempt exited $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

    if ($code -eq 0) { break }
    if (-not (Test-Path $Resume)) {
        Add-Content -Path $log -Value "=== no checkpoint to resume from; giving up ==="
        break
    }
    Start-Sleep -Seconds 20
}
