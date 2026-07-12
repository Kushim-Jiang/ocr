"""Run inference on tests/data SVGs using ids_ocr_baseline_best_2.pt"""

import sys, io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cairosvg
import torch
from PIL import Image
from torchvision import transforms
from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer

# Import the simplify functions from the test file
import tests.test_inference as ti

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load vocab & model
tokenizer = IDSTokenizer.load_vocab("data/vocab.txt")
model = IDSOCRModel(
    vocab_size=tokenizer.vocab_size,
    bos_id=tokenizer.bos_id,
    eos_id=tokenizer.eos_id,
    pad_id=tokenizer.pad_id,
).to(device)

ckpt = torch.load("checkpoints/ids_ocr_baseline_best_2.pt", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"Loaded checkpoint (epoch {ckpt.get('epoch', '?')})")

# Build simplify cache (may take a moment)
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
    simplified = ti._simplify_ids(ids_str)
    print(f"  {svg_path.stem:20s}  {simplified}")
