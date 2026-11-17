# Overnight loop: keep rotating in-domain counterfactual arrangements.
#
# Two rounds in a row were positive (+0.38/+0.89, then +0.32/+0.20 on the full
# 4,405), which is the only data line this session that improved on both axes
# repeatedly.  So the last hours go to more of it rather than to a new lever: each
# round draws 200k fresh chart-style compositions, mixes 100k font rows in, trains
# three epochs from the previous best, and scores the full holdout so the morning
# can pick the best checkpoint instead of the last one.
param(
    [string]$Init = "temp/gen/vitcc2_best.pt",
    [int]$Rounds = 7,
    [string]$Deadline = "2026-11-18T07:30:00"
)
$ErrorActionPreference = "Continue"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$PSNativeCommandUseErrorActionPreference = $false

$dl = [datetime]::Parse($Deadline)
$best = $Init
for ($i = 1; $i -le $Rounds; $i++) {
    if ((Get-Date) -ge $dl) { Write-Output "deadline reached before round $i"; break }
    $dir = "data_compose_loop$i"
    $mix = "temp/gen/mix_loop$i.jsonl"
    $run = "vitloop$i"
    Write-Output "=== round $i  init=$best  $(Get-Date -Format 'HH:mm') ==="

    & .venv\Scripts\python.exe -m tools.gen_compose --count 200000 --out-dir $dir `
        --workers 10 --max-ids-chars 12 --chart-parts --seed (200 + $i) *> "temp/gen/compose_loop$i.log"
    & .venv\Scripts\python.exe -m tools.make_chart_mix --compose-dir $dir --tag "comploop$i" `
        --font-rows 100000 --font-seed (70 + $i) --out $mix --mix-seed (500 + $i) *> "temp/gen/mix_loop$i.log"

    & .venv\Scripts\python.exe -m tools.train_gen `
        --data-root data_hi --image-size 224 --patch-size 16 --enc-vit `
        --embed-dim 256 --dec-depth 3 --num-heads 8 `
        --batch-size 40 --accum 2 --lr 3e-5 --epochs 3 --workers 8 `
        --eval-every 1 --eval-samples 200 --beam 4 `
        --amp bf16 --loss ce --canon-labels --seed (40 + $i) `
        --save-dir temp/gen --vocab temp/gen/s1_vocab.txt `
        --mix-labels $mix --mix-rows 0 --extra-images "data_fonts384,$dir" `
        --init-from $best --init-partial --run-name $run --deadline $Deadline *> "temp/gen/$run.log"

    & .venv\Scripts\python.exe -m tools.eval_vs --ckpt "temp/gen/${run}_best.pt" --n 0 --source lo `
        --out "temp/gen/$run.full.json" *> "temp/gen/$run.eval.log"
    Write-Output (Get-Content "temp/gen/$run.eval.log" -Tail 1)
    if (Test-Path "temp/gen/${run}_best.pt") { $best = "temp/gen/${run}_best.pt" }
}
Write-Output "loop done, best=$best"
