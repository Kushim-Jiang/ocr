"""Why is teacher-forced accuracy 1.0000 while greedy decoding is 0.7650?

Those two cannot both be true.  At step 0 both see the same input (BOS alone), so
if the model's argmax equals the gold token at every position given the true
prefix, greedy decoding must reproduce the sequence exactly.

This script compares the two paths position by position on the same images:

* teacher-forced argmax at each position, given the gold prefix;
* the token the incremental decoder actually emits at the same position.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer
from tools.target_set import canonical_form


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tok = IDSTokenizer.load_vocab("temp/gen/night1_vocab.txt")
    ck = torch.load("temp/gen/night1_best.pt", map_location="cuda", weights_only=False)
    a = ck["args"]
    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        img_size=a["image_size"], embed_dim=a["embed_dim"], enc_depth=a["enc_depth"],
        dec_depth=a["dec_depth"], num_heads=a["num_heads"], max_seq_len=a["max_seq_len"],
    ).cuda()
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    rows = [json.loads(ln) for ln in open("data_codecharts/labels_c150.jsonl", encoding="utf-8") if ln]
    rows = [e for e in rows if e.get("ids") and e.get("composed")]
    random.Random(a["seed"]).shuffle(rows)
    va = [dict(e, ids=canonical_form(e["ids"])) for e in rows[int(len(rows) * 0.97) :][:40]]

    tf = transforms.Compose([
        transforms.Resize((a["image_size"], a["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    im = torch.stack(
        [tf(Image.open("data_codecharts/images/" + e["file"]).convert("L")) for e in va]
    ).cuda()
    gold = torch.tensor(
        [tok.encode(e["ids"], max_len=a["max_seq_len"]) for e in va], device="cuda"
    )

    with torch.no_grad():
        logits_tf = model(im, gold[:, :-1])
        pred_tf = logits_tf.argmax(dim=-1)

        # Incremental decoding, one step at a time, recomputing the prefix exactly
        # the way constrained_beam does.
        seq = torch.full((len(va), 1), tok.bos_id, dtype=torch.long, device="cuda")
        pred_inc = []
        for _ in range(a["max_seq_len"] - 1):
            T = seq.shape[1]
            x = model.decoder.token_embed(seq) + model.decoder.pos_embed[:, :T, :]
            mask = model.decoder._causal_mask(T, "cuda")
            for blk in model.decoder.blocks:
                x = blk(x, model.encoder(im), self_mask=mask)
            step = model.decoder.lm_head(model.decoder.norm(x))[:, -1, :].argmax(-1, keepdim=True)
            pred_inc.append(step)
            seq = torch.cat([seq, step], dim=1)
        pred_inc = torch.cat(pred_inc, dim=1)

    tgt = gold[:, 1:]
    live = tgt != tok.pad_id
    tf_ok = ((pred_tf == tgt) | ~live).all(dim=1)
    inc_ok = ((pred_inc[:, : tgt.shape[1]] == tgt) | ~live).all(dim=1)
    print(f"teacher-forced whole-seq : {tf_ok.float().mean().item():.4f}")
    print(f"incremental whole-seq    : {inc_ok.float().mean().item():.4f}")

    # Where do the two disagree on the very same position?
    n = min(pred_tf.shape[1], pred_inc.shape[1])
    diff = (pred_tf[:, :n] != pred_inc[:, :n]) & live[:, :n]
    print(f"positions where the two paths disagree: {int(diff.sum())}")
    if int(diff.sum()):
        b, t = (diff.nonzero()[0]).tolist()
        print(f"  first at row {b}, pos {t}: TF {tok._id_to_token[int(pred_tf[b, t])]!r} "
              f"vs incremental {tok._id_to_token[int(pred_inc[b, t])]!r}, "
              f"gold {tok._id_to_token[int(tgt[b, t])]!r}")
        print(f"  first disagreement at step 0? {bool(diff[:, 0].any())}")
        print(f"  teacher-forced correct at step 0: "
              f"{float((((pred_tf[:, 0] == tgt[:, 0]) | ~live[:, 0]).float().mean())):.4f}")


if __name__ == "__main__":
    main()
