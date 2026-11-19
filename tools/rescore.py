"""Re-rank a checkpoint's beam candidates by rescoring, not by re-searching.

The pool has an equivalent answer for `any_char` 0.9646 of the holdout while rank-1 is
0.9344, so three points sit in "the right answer is in the beam but ranked lower".  Two
attempts at that have already failed: averaging *distributions inside the beam* (the
ensemble path) and a pooled-dot verifier (HISTORY 5.39).  This is the third shape of the
same idea, and the only one not yet tried: keep the beam unchanged and only re-rank its
K strings, scoring each one teacher-forced under

  * more than one model (a second, independently trained decoder votes), and/or
  * more than one view of the image (scale jitter),

then pick the argmax.  Because the candidate set is fixed, a bad scorer can only
reorder it -- it cannot make the pool smaller -- which is what makes this measurable on
an existing dump instead of a new training run.

    python -m tools.rescore --dump temp/gen/vitnest2.full.json \
        --ckpt temp/gen/vitnest2_best.pt --extra temp/gen/vitb2_best.pt --views 1.0 1.12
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

from model.model import (  # noqa: E402
    IDSOCRModel,
    load_generator_state,
    model_kwargs_from_checkpoint,
)
from model.tokenizer import IDSTokenizer  # noqa: E402
from tools.eval_vs import pool_memory, vocab_for  # noqa: E402
from tools.structure import Normalizer  # noqa: E402

ROOTS = {"lo": Path("data_codecharts"), "hi": Path("data_hi")}


def load_model(ckpt: Path, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    tok = IDSTokenizer.load_vocab(vocab_for(ckpt))
    model = IDSOCRModel(vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
                        pad_id=tok.pad_id, **model_kwargs_from_checkpoint(ck)).to(device).eval()
    load_generator_state(model, ck["model_state_dict"])
    a = ck.get("args") or {}
    return model, tok, int(a.get("image_size", 128)), int(a.get("mem_pool", 1) or 1)


@torch.no_grad()
def score(model, tok, memory, texts: list[str]) -> torch.Tensor:
    """Teacher-forced mean log-probability per text, given the encoder memory."""
    pad = tok.pad_id
    width = max(len(tok.encode(t, max_len=model.decoder.max_seq_len)) for t in texts)
    ids = torch.full((len(texts), width), pad, dtype=torch.long, device=memory.device)
    for i, t in enumerate(texts):
        enc = tok.encode(t, max_len=model.decoder.max_seq_len)
        ids[i, : len(enc)] = torch.tensor(enc, dtype=torch.long, device=memory.device)
    inp, tgt = ids[:, :-1], ids[:, 1:]
    nll = F.cross_entropy(model.decoder(inp, memory).reshape(-1, tok.vocab_size),
                          tgt.reshape(-1), reduction="none", ignore_index=pad).view(len(texts), -1)
    keep = (tgt != pad).float()
    return -(nll * keep).sum(1) / keep.sum(1).clamp(min=1.0)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--extra", default="", help="comma-separated additional scorers")
    ap.add_argument("--views", nargs="*", type=float, default=None,
                    help="scale multipliers scored per image, averaged (e.g. 1.0 1.12)")
    ap.add_argument("--source", default="lo", choices=list(ROOTS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = ROOTS[args.source]
    norm = Normalizer.with_labels(root / "labels_extj.jsonl")
    rows = json.loads(Path(args.dump).read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]

    scorers = [load_model(Path(args.ckpt), device)]
    for spec in [s for s in args.extra.split(",") if s]:
        scorers.append(load_model(Path(spec), device))
    visuals = [1.0] if not args.views else list(args.views)
    print(f"{len(rows)} rows, {len(scorers)} scorer(s), views {visuals}", flush=True)

    base_c = base_i = pick_c = pick_i = oracle = 0
    changed = 0
    for r in rows:
        cands = [c for c in (r.get("cands") or [r.get("pred", "")]) if c]
        if not cands:
            continue
        total = torch.zeros(len(cands), device=device)
        for model, tok, size, mem_pool in scorers:
            patch = getattr(model.encoder, "patch_size", 16)
            for v in visuals:
                side = max(patch, int(round(size * v / patch)) * patch)
                a = np.asarray(Image.open(root / "images" / r["file"]).convert("L").resize(
                    (side, side), Image.BILINEAR), dtype=np.float32)
                xb = torch.from_numpy(a / 127.5 - 1.0)[None, None].to(device)
                mem = pool_memory(model.encoder(xb), mem_pool).expand(len(cands), -1, -1)
                total += score(model, tok, mem, cands)
        pick = cands[int(total.argmax())]
        changed += pick != cands[0]
        base_c += bool(norm.same(cands[0], r["composed"]))
        base_i += bool(norm.same(cands[0], r["gold"]))
        pick_c += bool(norm.same(pick, r["composed"]))
        pick_i += bool(norm.same(pick, r["gold"]))
        oracle += any(norm.same(c, r["composed"]) for c in cands)

    n = len(rows)
    print(f"  rank-1 (no rescoring)  vs_char {base_c / n:.4f}  vs_ids {base_i / n:.4f}")
    print(f"  rescorer               vs_char {pick_c / n:.4f}  vs_ids {pick_i / n:.4f}   "
          f"(changed {changed / n:.1%})")
    print(f"  pool oracle (vs_char)  {oracle / n:.4f}")


if __name__ == "__main__":
    main()
