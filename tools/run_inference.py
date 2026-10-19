"""Run inference on tests/data SVGs.

Usage::

    python -m tools.run_inference [--vocab data_codecharts/vocab.txt] [--ckpt checkpoints/ids_ocr_components_best.pt]
"""

import sys, io, argparse
from pathlib import Path

# Ensure UTF-8 output on Windows consoles (IDC chars not in GBK)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cairosvg
import torch
from PIL import Image
from torchvision import transforms
from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer

# Import the simplify functions from the test file
import tests.test_inference as ti

parser = argparse.ArgumentParser()
parser.add_argument("--vocab", default="data_codecharts/vocab.txt")
parser.add_argument("--ckpt", default="checkpoints/ids_ocr_components_best.pt")
parser.add_argument("--show-raw", action="store_true", help="also print raw decoded IDS string")
parser.add_argument("--no-simplify", action="store_true", help="skip slow simplify-cache build; print raw output only")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load vocab & model
tokenizer = IDSTokenizer.load_vocab(args.vocab)
print(f"Vocab size: {tokenizer.vocab_size} (from {args.vocab})")
model = IDSOCRModel(
    vocab_size=tokenizer.vocab_size,
    bos_id=tokenizer.bos_id,
    eos_id=tokenizer.eos_id,
    pad_id=tokenizer.pad_id,
).to(device)

ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"Loaded checkpoint {args.ckpt} (epoch {ckpt.get('epoch', '?')})")

# Build simplify cache (may take a moment) — skip when not needed
if args.no_simplify:
    print("Simplification disabled (--no-simplify)")
else:
    print("Building simplify cache...")
    ti.ROOT = Path(__file__).resolve().parent.parent
    ti._build_simplify_cache()
    print("Done.")

transform = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
)

svg_files = sorted(Path("tests/data").glob("*.svg"))
print(f"\nFound {len(svg_files)} SVG files\n")

for svg_path in svg_files:
    png = cairosvg.svg2png(url=str(svg_path), output_width=128, output_height=128)
    rgba = Image.open(io.BytesIO(png)).convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, rgba).convert("L")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        token_ids = model.generate(tensor, max_len=64)[0]
    ids_str = tokenizer.decode(token_ids.tolist(), strip_special=True)
    if args.no_simplify:
        print(f"  {svg_path.stem:20s}  {ids_str}")
    else:
        simplified = ti._simplify_ids(ids_str)
        if args.show_raw:
            print(f"  {svg_path.stem:20s}  raw={ids_str!r}")
        print(f"  {svg_path.stem:20s}  {simplified}")
