# Variant-aware labels: the per-style dialect loss was -7.2 on T and -11.2 on K.
#
# `tools/relabel_variants.py` rewrote 12.3% of the font rows with the decomposition
# their own style family is drawn with (T for the Taiwanese faces), which the shared
# one-label-per-character scheme could not express.  This run trains on that
# relabelled corpus, with the T rows over-sampled to 1/3 so the signal is not
# drowned by the 30 other faces.
$ErrorActionPreference = "Continue"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$PSNativeCommandUseErrorActionPreference = $false

$limit = (Get-Date).AddMinutes(90)
while ((Get-Date) -lt $limit) {
    if ((Get-Content temp\gen\vitj.log -Tail 3 | Out-String) -match 'done') { break }
    Start-Sleep -Seconds 30
}

& .venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_hi --image-size 224 --patch-size 16 --enc-vit `
    --embed-dim 256 --dec-depth 3 --num-heads 8 `
    --batch-size 40 --accum 2 --lr 4e-5 --epochs 2 --workers 8 `
    --eval-every 1 --eval-samples 200 --beam 4 `
    --amp bf16 --loss ce --canon-labels --seed 23 `
    --save-dir temp/gen --vocab temp/gen/s1_vocab.txt `
    --mix-labels temp/gen/mix_variant.jsonl --mix-rows 0 `
    --extra-images data_fonts384,data_compose5 `
    --init-from temp/gen/vit5_best.pt --init-partial `
    --run-name vitvar --deadline 2026-11-17T17:30:00 *> temp/gen/vitvar.log
Write-Output "vitvar exit $LASTEXITCODE"
