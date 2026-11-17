# Phase 2 of the larger-decoder run: same architecture, more data per epoch.
#
# vitd trains a 4x384 decoder (7 M params, 31.5 M total) on top of the pretrained
# ViT-S/16, from scratch, on the 555k-row corpus.  Once its cosine schedule is spent,
# the remaining variable is data: mix_big is 750k rows (150k fonts + 600k
# counterfactual compositions), i.e. three times the diversity per epoch.
$ErrorActionPreference = "Continue"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$PSNativeCommandUseErrorActionPreference = $false

$limit = (Get-Date).AddMinutes(120)
while ((Get-Date) -lt $limit) {
    if ((Get-Content temp\gen\vitd.log -Tail 3 | Out-String) -match 'done') { break }
    Start-Sleep -Seconds 30
}

& .venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_hi --image-size 224 --patch-size 16 --enc-vit `
    --embed-dim 384 --dec-depth 4 --num-heads 6 `
    --batch-size 32 --accum 2 --lr 1e-4 --epochs 6 --workers 8 `
    --eval-every 1 --eval-samples 200 --beam 4 `
    --amp bf16 --loss ce --canon-labels --seed 22 `
    --save-dir temp/gen --vocab temp/gen/s1_vocab.txt `
    --mix-labels temp/gen/mix_big.jsonl --mix-rows 0 `
    --extra-images data_fonts384,data_compose,data_compose2,data_compose3,data_compose4 `
    --init-from temp/gen/vitd_best.pt --init-partial `
    --run-name vitd2 --deadline 2026-11-17T18:30:00 *> temp/gen/vitd2.log
Write-Output "vitd2 exit $LASTEXITCODE"
