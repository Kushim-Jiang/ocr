# Two more rounds of in-domain counterfactual arrangements, on the extended vocabulary.
#
# The vocabulary fix changed what the model can write, and every data lever the
# session found (chart-style compositions, rotated each round) was measured on the old
# 235-token vocabulary.  This re-runs the winning data recipe on the 380-token one, so
# the final checkpoint is trained on the data that works *and* can write 100% of the
# labels.  Two rounds, then the deadline stops it.
param(
    [string]$Init = "temp/gen/vitprim2_best.pt",
    [int]$Rounds = 2,
    [string]$Deadline = "2026-11-18T02:30:00"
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
    $dir = "data_compose_p$i"
    $mix = "temp/gen/mix_p$i.jsonl"
    $run = "vitp$i"
    Write-Output "=== round $i  init=$best  $(Get-Date -Format 'HH:mm') ==="
    & .venv\Scripts\python.exe -m tools.gen_compose --count 200000 --out-dir $dir `
        --workers 10 --max-ids-chars 12 --chart-parts --seed (600 + $i) *> "temp/gen/compose_p$i.log"
    & .venv\Scripts\python.exe -m tools.make_chart_mix --compose-dir $dir --tag "comploop$i" `
        --font-rows 100000 --font-seed (90 + $i) --out $mix --mix-seed (700 + $i) *> "temp/gen/mix_p$i.log"
    & .venv\Scripts\python.exe -m tools.train_gen `
        --data-root data_hi --image-size 224 --patch-size 16 --enc-vit `
        --embed-dim 256 --dec-depth 3 --num-heads 8 `
        --batch-size 40 --accum 2 --lr 4e-5 --epochs 3 --workers 8 `
        --eval-every 1 --eval-samples 200 --beam 4 `
        --amp bf16 --loss ce --canon-labels --seed (60 + $i) `
        --save-dir temp/gen --vocab temp/gen/s1_vocab_prim.txt `
        --mix-labels $mix --mix-rows 0 --extra-images "data_fonts384,$dir" `
        --init-from $best --init-partial --run-name $run --deadline $Deadline *> "temp/gen/$run.log"
    Copy-Item temp/gen/s1_vocab_prim.txt "temp/gen/${run}_vocab.txt" -Force
    & .venv\Scripts\python.exe -m tools.eval_vs --ckpt "temp/gen/${run}_best.pt" --n 0 --source lo `
        --out "temp/gen/$run.full.json" *> "temp/gen/$run.eval.log"
    Write-Output (Get-Content "temp/gen/$run.eval.log" -Tail 1)
    if (Test-Path "temp/gen/${run}_best.pt") { $best = "temp/gen/${run}_best.pt" }
}
Write-Output "loop done, best=$best"
