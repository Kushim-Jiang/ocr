# Everything the final table needs, in one run: accuracy, arrangement, open-vocab, speed.
#
#   .\tools\run_final_battery.ps1 -Ckpt temp/gen/vit3_best.pt -Name vit3
#
# Deliberately one process at a time: on this 8 GB card two concurrent GPU jobs run
# ~3x slower each, which is longer than running them back to back.
param(
    [string]$Ckpt = "temp/gen/vit3_best.pt",
    [string]$Name = "vit3",
    [int]$Beam = 4
)
$ErrorActionPreference = "Continue"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$PSNativeCommandUseErrorActionPreference = $false

Write-Output "=== $Name : full holdout 4,405 (vs_char / vs_ids) ==="
& .venv\Scripts\python.exe -m tools.eval_vs --ckpt $Ckpt --n 0 --source lo --beam $Beam --out "temp/gen/$Name.full.json"

Write-Output "=== $Name : counterfactual arrangement (keeps) ==="
& .venv\Scripts\python.exe -m tools.structure_readout --ckpt $Ckpt --n 120 --beam $Beam --dump "temp/gen/$Name.readout.json"

Write-Output "=== $Name : open-vocabulary probe (non-character glyphs) ==="
& .venv\Scripts\python.exe -m tools.open_vocab_probe --n 100 --ckpt $Ckpt --out "temp/gen/$Name.openvocab.json"

Write-Output "=== $Name : speed (single + batch, ours vs GlyphStudio vs han2ids) ==="
& .venv\Scripts\python.exe -m tools.bench_inference --systems ours,gs2,han2ids --ours $Ckpt `
    --n 8 --repeat 5 --beams 1 4 --json "temp/gen/$Name.bench.json"

Write-Output "=== cross-system table (all dumps, same equivalence table) ==="
& .venv\Scripts\python.exe temp\gs\compare_systems.py `
    res192_best=temp/gen/res192_best.full.json `
    comp2_best=temp/gen/comp2_best.full.json `
    "$Name=$($Ckpt -replace '\.pt$', '.full.json')" 2>&1 | Select-Object -Last 14
Write-Output "battery done for $Name"
