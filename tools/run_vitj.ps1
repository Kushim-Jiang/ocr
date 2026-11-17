# The last untested knob: stroke-weight jitter, matched against vit5.
#
# `--stroke-jitter p` dilates or erodes the ink by one pixel on p of the rows.  It was
# added when the measured style gap was "the 12 chart families differ most in stroke
# weight", and never got a controlled run; the font corpus now supplies weight
# diversity (audit ratios 0.83-1.60), so this either adds something the typefaces do
# not, or it is redundant.  vit5 is the matched control: same init, same mix, same two
# epochs, same lr, only without the jitter.
$ErrorActionPreference = "Continue"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$PSNativeCommandUseErrorActionPreference = $false

$limit = (Get-Date).AddMinutes(100)
while ((Get-Date) -lt $limit) {
    if ((Get-Content temp\gen\vitd.log -Tail 3 | Out-String) -match 'done') { break }
    Start-Sleep -Seconds 30
}

& .venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_hi --image-size 224 --patch-size 16 --enc-vit `
    --embed-dim 256 --dec-depth 3 --num-heads 8 `
    --batch-size 40 --accum 2 --lr 5e-5 --epochs 2 --workers 8 `
    --eval-every 1 --eval-samples 200 --beam 4 `
    --amp bf16 --loss ce --canon-labels --seed 18 --stroke-jitter 0.3 `
    --save-dir temp/gen --vocab temp/gen/s1_vocab.txt `
    --mix-labels temp/gen/mix_big.jsonl --mix-rows 0 `
    --extra-images data_fonts384,data_compose,data_compose2,data_compose3,data_compose4 `
    --init-from temp/gen/vit3_best.pt --init-partial `
    --run-name vitj --deadline 2026-11-17T17:00:00 *> temp/gen/vitj.log
Write-Output "vitj exit $LASTEXITCODE"
