# Reduced-scale A/B of --crop-aug, warm from res192_best.
#
# Why reduced: a full 192 px epoch over 255k rows is 64 min, and the question here
# is only the *sign* of the lever.  Both arms see the same number of row instances
# per step (arm A is 43k unique rows + ~47.5% crop rows, arm B 64k unique rows), the
# same init, schedule and seed, so the difference between them is the augmentation
# and nothing else.  Result (600 rows, vs_char): 0.7083 -> 0.6883, i.e. negative;
# see HISTORY 5.22.2 for the mechanism.
$ErrorActionPreference = "Continue"
Set-Location d:\Github\ocr
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$PSNativeCommandUseErrorActionPreference = $false

$common = @(
  "-m", "tools.train_gen",
  "--data-root", "data_hi", "--image-size", "192", "--patch-size", "4",
  "--enc-stages", "1", "--enc-width", "256", "--enc-depths", "6", "--enc-window", "8",
  "--embed-dim", "256", "--dec-depth", "3", "--num-heads", "8",
  "--batch-size", "24", "--accum", "2", "--lr", "6e-5", "--epochs", "2",
  "--workers", "8", "--eval-every", "2", "--eval-samples", "100", "--beam", "2",
  "--amp", "bf16", "--loss", "ce", "--canon-labels", "--seed", "11",
  "--save-dir", "temp/gen", "--vocab", "temp/gen/s1_vocab.txt",
  "--init-from", "temp/gen/res192_best.pt",
  "--deadline", "2026-11-18T11:00:00"
)

& .venv\Scripts\python.exe @common --max-train 100000 --run-name ab_cropoff *> temp/gen/ab_cropoff.log
& .venv\Scripts\python.exe @common --max-train 68000 --crop-aug 0.5 --run-name ab_cropon *> temp/gen/ab_cropon.log
Write-Output "ab done"