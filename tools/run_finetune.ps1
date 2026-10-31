#!/usr/bin/env pwsh
# Fine-tune `s2k_best` with exactly one experimental knob, under a restart watchdog.
#
# All the runs below share init, schedule, data and vocabulary, so the only
# difference between them is the knob -- that is the whole point, because two of
# the three hypotheses were later found to be explained by "it trained longer".
#
#   .\tools\run_finetune.ps1 -RunName ctrl1                       # control: 4 plain epochs
#   .\tools\run_finetune.ps1 -RunName style1 -StyleBalance        # style prior (report 3.1)
#   .\tools\run_finetune.ps1 -RunName mr1 -MultiRef 2 -Granular   # equivalence class (6.3.1)
#
# Four epochs at lr 1e-4 from `s2k_best`, not 20 from scratch: these are
# experiments, and a 16-hour run should not be spent on a hypothesis whose
# headroom has not been measured first.
#
# The watchdog exists because the first long run in this project died mid-epoch
# with no traceback and no OOM.  The trainer exits 0 on --epochs or --deadline and
# non-zero when killed, so "non-zero and before the deadline" is the restart
# condition, and every restart resumes from *_last.pt.
param(
    [string]$Deadline = "2026-10-31T12:00:00",
    [int]$Epochs = 4,
    [string]$RunName = "ft",
    [double]$Lr = 1e-4,
    [switch]$StyleBalance,
    [double]$StyleHi = 8.0,
    [int]$MultiRef = 0,
    [switch]$Granular,
    [int]$MultiRefCap = 8,
    [int]$EncWindow = 8,
    [int]$ImageSize = 128,
    [int]$BatchSize = 40,
    [int]$Accum = 2,
    [int]$EvalSamples = 200,
    [int]$EvalBeam = 4,
    [double]$StrokeJitter = 0.0,
    [double]$CropAug = 0.0,
    [switch]$InitPartial,
    [string]$InitFrom = "temp/gen/s2k_best.pt"
)
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

    $dl = [datetime]::Parse($Deadline)
$log = "temp\gen\$RunName.log"
$last = "temp/gen/${RunName}_last.pt"
$attempt = 0

# A native command writing to stderr (a Python traceback) must not terminate this
# script: that is exactly the case the watchdog exists for.  Without this the
# first non-zero exit killed the retry loop and the run was simply lost.
$PSNativeCommandUseErrorActionPreference = $false
$ErrorActionPreference = "Continue"

while ((Get-Date) -lt $dl) {
    $attempt++
    Add-Content -Path $log -Value "`n=== watchdog attempt $attempt at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

    $targs = @(
        "-m", "tools.train_gen",
        "--data-root", "data_hi", "--image-size", "$ImageSize", "--patch-size", "4",
        "--enc-stages", "1", "--enc-depths", "6", "--enc-width", "256",
        "--enc-window", "$EncWindow",
        "--embed-dim", "256", "--dec-depth", "3", "--num-heads", "8",
        "--batch-size", "$BatchSize", "--accum", "$Accum", "--lr", "$Lr",
        "--epochs", "$Epochs", "--workers", "6",
        "--eval-every", "1", "--eval-samples", "$EvalSamples", "--beam", "$EvalBeam",
        "--amp", "bf16",
        "--loss", "ce", "--canon-labels",
        "--seed", "11", "--run-name", $RunName, "--save-dir", "temp/gen",
        "--vocab", "temp/gen/s1_vocab.txt",
        "--deadline", $Deadline
    )
    if ($StyleBalance) { $targs += @("--style-balance", "--style-hi", "$StyleHi") }
    if ($StrokeJitter -gt 0) { $targs += @("--stroke-jitter", "$StrokeJitter") }
    if ($CropAug -gt 0) { $targs += @("--crop-aug", "$CropAug") }
    if ($MultiRef -gt 1) {
        $targs += @("--multi-ref", "$MultiRef", "--multi-ref-cap", "$MultiRefCap")
        if ($Granular) { $targs += "--multi-ref-granular" }
    }
    if (Test-Path $last) {
        $targs += @("--resume", $last)
    } else {
        $targs += @("--init-from", $InitFrom)
        if ($InitPartial) { $targs += "--init-partial" }
    }

    & .venv\Scripts\python.exe @targs *>> $log
    $code = $LASTEXITCODE
    Add-Content -Path $log -Value "=== attempt $attempt exited $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

    if ($code -eq 0) { break }
    Start-Sleep -Seconds 20
}
