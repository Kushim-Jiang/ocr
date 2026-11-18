"""Re-rank a checkpoint's beam with the learned verifier.

Reads the per-row dump that `tools/eval_vs.py --out` writes (gold, composed, cands),
scores every candidate with the verifier, and reports `vs_char` / `vs_ids` for the
verifier's pick next to the generator's rank-1 and the pool's oracle.

    python -m tools.rerank --dump temp/gen/vitprim2.full.json --verifier temp/gen/verifier.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint  # noqa: E402
from model.tokenizer import IDSTokenizer  # noqa: E402
from tools.structure import Normalizer  # noqa: E402
from tools.train_verifier import Verifier  # noqa: E402

ROOTS = {"lo": Path("data_codecharts"), "hi": Path("data_hi")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--source", default="lo", choices=list(ROOTS))
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.verifier, map_location=device, weights_only=False)
    vargs = state.get("args") or {}
    tok = IDSTokenizer.load_vocab(Path(vargs.get("vocab", "temp/gen/s1_vocab_prim.txt")))
    gen_ck = torch.load(vargs["gen"], map_location=device, weights_only=False)
    gen = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                      pad_id=tok.pad_id, **model_kwargs_from_checkpoint(gen_ck)).to(device).eval()
    gen.load_state_dict(gen_ck["model_state_dict"])
    model = Verifier(gen.encoder, tok.vocab_size).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    root = ROOTS[args.source]
    rows = json.loads(Path(args.dump).read_text(encoding="utf-8"))
    norm = Normalizer.with_labels(root / "labels_extj.jsonl")
    pad = tok.pad_id
    size = int(vargs.get("image_size", args.image_size))

    def encode(texts: list[str]) -> torch.Tensor:
        ids = [tok.encode(t, max_len=96) for t in texts]
        width = max(len(s) for s in ids)
        lb = torch.full((len(ids), width), pad, dtype=torch.long)
        for i, s in enumerate(ids):
            lb[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return lb.to(device)

    base_c = base_i = pick_c = pick_i = oracle_c = oracle_i = 0
    changed = 0
    n = 0
    for r in rows:
        cands = [c for c in (r.get("cands") or [r.get("pred", "")]) if c]
        if not cands:
            continue
        n += 1
        a = np.asarray(Image.open(root / "images" / r["file"]).convert("L").resize((size, size),
                                                                                   Image.BILINEAR),
                       dtype=np.float32)
        xb = torch.from_numpy(a / 127.5 - 1.0)[None, None].to(device)
        with torch.no_grad():
            iv = F.normalize(model.image_vec(xb), dim=-1)
            tv = F.normalize(model.text_vec(encode(cands), pad), dim=-1)
            s = (iv @ tv.T).squeeze(0)
        pick = cands[int(s.argmax())]
        changed += pick != cands[0]
        base_c += bool(norm.same(cands[0], r["composed"]))
        base_i += bool(norm.same(cands[0], r["gold"]))
        pick_c += bool(norm.same(pick, r["composed"]))
        pick_i += bool(norm.same(pick, r["gold"]))
        oracle_c += any(norm.same(c, r["composed"]) for c in cands)
        oracle_i += any(norm.same(c, r["gold"]) for c in cands)

    print(f"{Path(args.dump).stem}: n={n}")
    print(f"  generator rank-1   vs_char {base_c / n:.4f}  vs_ids {base_i / n:.4f}")
    print(f"  verifier pick      vs_char {pick_c / n:.4f}  vs_ids {pick_i / n:.4f}   "
          f"(changed {changed / n:.1%})")
    print(f"  pool oracle        vs_char {oracle_c / n:.4f}  vs_ids {oracle_i / n:.4f}")


if __name__ == "__main__":
    main()
