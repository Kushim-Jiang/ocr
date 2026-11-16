# Continue the ViT run on the broad mix after vit1 finishes.
#
# The ViT at 4 epochs already reads arrangement (structure readout keeps=0.0000 vs
# 0.7750 for the Swin), because a ViT carries absolute position embeddings.  It is
# ~2 points behind on vs_char, so this run spends the remaining budget on the one
# axis that is still open: more passes over the broad corpus (chart + 150k fonts +
# 600k counterfactual compositions).
$ErrorActionPreference = "Continue"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$PSNativeCommandUseErrorActionPreference = $false

# Wait for the current ViT run to write "done" (or for its deadline to pass).
$limit = (Get-Date).AddMinutes(40)
while ((Get-Date) -lt $limit) {
    if ((Get-Content temp\gen\vit1.log -Tail 3 | Out-String) -match 'done') { break }
    Start-Sleep -Seconds 30
}

& .venv\Scripts\python.exe -m tools.train_gen `
    --data-root data_hi --image-size 224 --patch-size 16 --enc-vit `
    --embed-dim 256 --dec-depth 3 --num-heads 8 `
    --batch-size 40 --accum 2 --lr 8e-5 --epochs 3 --workers 8 `
    --eval-every 1 --eval-samples 200 --beam 4 `
    --amp bf16 --loss ce --canon-labels --seed 14 `
    --save-dir temp/gen --vocab temp/gen/s1_vocab.txt `
    --mix-labels temp/gen/mix_big.jsonl --mix-rows 0 `
    --extra-images data_fonts384,data_compose,data_compose2,data_compose3,data_compose4 `
    --init-from temp/gen/vit1_best.pt --init-partial `
    --run-name vit2 --deadline 2026-11-18T06:50:00 *> temp/gen/vit2.log
Write-Output "vit2 exit $LASTEXITCODE"
