# One more short ViT cycle, then the final battery.
#
# vit2 finished three passes over the broad corpus (chart + 150k fonts + 600k
# counterfactual compositions) and set a new best on its holdout slice each epoch,
# so the cheapest remaining gain is another annealed cycle rather than a new lever.
# The deadline is set so the run ends with time to measure and write up.
$ErrorActionPreference = "Continue"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$PSNativeCommandUseErrorActionPreference = $false

$limit = (Get-Date).AddMinutes(75)
while ((Get-Date) -lt $limit) {
    if ((Get-Content temp\gen\vit2.log -Tail 3 | Out-String) -match 'done') { break }
    Start-Sleep -Seconds 30
}

& .venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_hi --image-size 224 --patch-size 16 --enc-vit `
    --embed-dim 256 --dec-depth 3 --num-heads 8 `
    --batch-size 40 --accum 2 --lr 6e-5 --epochs 2 --workers 8 `
    --eval-every 1 --eval-samples 200 --beam 4 `
    --amp bf16 --loss ce --canon-labels --seed 15 `
    --save-dir temp/gen --vocab temp/gen/s1_vocab.txt `
    --mix-labels temp/gen/mix_pos.jsonl --mix-rows 0 `
    --extra-images data_fonts384,data_compose5 `
    --init-from temp/gen/vit2_best.pt --init-partial `
    --run-name vit3 --deadline 2026-11-18T07:55:00 *> temp/gen/vit3.log
Write-Output "vit3 exit $LASTEXITCODE"
