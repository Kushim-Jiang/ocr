# Fine-tune res192_best on the style-diversity corpus, with component-crop augmentation.
#
# Two changes, both aimed at the measured error class ("structure right, component
# wrong", 19.3% of misses):
#   --mix-labels data_fonts384/labels.jsonl  same characters in ~40 real typefaces
#                                            (frame coverage matched to 0.708, see
#                                            tools/gen_font_glyphs.py)
#   --crop-aug 0.5                           the operand alone, upscaled to the full
#                                            input, supervised by its own IDS
#
# Ext J characters are filtered out of the mix inside train_gen, so the 4,298
# holdout characters still contribute zero training images.
param(
    [string]$RunName = "font1",
    [int]$Epochs = 2,
    [double]$Lr = 6e-5,
    [int]$MixRows = 130000,
    [double]$CropAug = 0.5,
    [int]$ImageSize = 192,
    [int]$BatchSize = 24,
    [switch]$EncPos,
    [string]$InitFrom = "temp/gen/res192_best.pt",
    [string]$Deadline = "2026-11-18T10:00:00"
)
$ErrorActionPreference = "Stop"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$PSNativeCommandUseErrorActionPreference = $false

$args2 = @(
    "-m", "tools.train_gen",
    "--data-root", "data_hi", "--image-size", "$ImageSize", "--patch-size", "4",
    "--enc-stages", "1", "--enc-depths", "6", "--enc-width", "256", "--enc-window", "8",
    "--embed-dim", "256", "--dec-depth", "3", "--num-heads", "8",
    "--batch-size", "$BatchSize", "--accum", "2", "--lr", "$Lr", "--epochs", "$Epochs",
    "--workers", "8", "--eval-every", "1", "--eval-samples", "200", "--beam", "4",
    "--amp", "bf16", "--loss", "ce", "--canon-labels", "--seed", "11",
    "--save-dir", "temp/gen", "--vocab", "temp/gen/s1_vocab.txt",
    "--mix-labels", "data_fonts384/labels.jsonl", "--mix-rows", "$MixRows",
    "--extra-images", "data_fonts384",
    "--crop-aug", "$CropAug",
    "--init-from", "$InitFrom", "--init-partial",
    "--run-name", $RunName, "--deadline", $Deadline
)
if ($EncPos) { $args2 += "--enc-pos" }
& .venv\Scripts\python.exe @args2 *> "temp/gen/$RunName.log"
Write-Output "exit $LASTEXITCODE"
