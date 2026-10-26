"""Do the two greedy paths actually disagree, or was the earlier gap a sample artefact?

An earlier check reported 1.0000 whole-sequence accuracy from a hand-written
incremental loop on 40 validation images, while `model.generate` reported 0.7650
on 200.  Both cannot be right.  This runs both paths over the *same* images and
compares token by token.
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
    va = [dict(e, ids=canonical_form(e["ids"])) for e in rows[int(len(rows) * 0.97) :][:200]]

    tf = transforms.Compose([
        transforms.Resize((a["image_size"], a["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    im = torch.stack(
        [tf(Image.open("data_codecharts/images/" + e["file"]).convert("L")) for e in va]
    ).cuda()
    mem = model.encoder(im)

    with torch.no_grad():
        from_gen = model.generate(im, max_len=a["max_seq_len"])

    with torch.no_grad():
        seq = torch.full((len(va), 1), tok.bos_id, dtype=torch.long, device="cuda")
        for _ in range(a["max_seq_len"] - 1):
            T = seq.shape[1]
            x = model.decoder.token_embed(seq) + model.decoder.pos_embed[:, :T, :]
            mask = model.decoder._causal_mask(T, "cuda")
            for blk in model.decoder.blocks:
                x = blk(x, mem, self_mask=mask)
            step = model.decoder.lm_head(model.decoder.norm(x))[:, -1, :].argmax(-1, keepdim=True)
            seq = torch.cat([seq, step], dim=1)
        from_manual = seq

    w = max(from_gen.shape[1], from_manual.shape[1])
    g = torch.full((len(va), w), tok.pad_id, dtype=torch.long, device="cuda")
    h = torch.full((len(va), w), tok.pad_id, dtype=torch.long, device="cuda")
    g[:, : from_gen.shape[1]] = from_gen
    h[:, : from_manual.shape[1]] = from_manual

    ok_g = (g == h).all(dim=1)
    print(f"rows where model.generate and the manual loop differ: {int((~ok_g).sum())}/{len(va)}")

    def acc(ids: torch.Tensor) -> float:
        hit = 0
        for row, e in zip(ids, va):
            pred = tok.decode(row.tolist(), strip_special=True)
            if canonical_form(pred) == canonical_form(e["ids"]):
                hit += 1
        return hit / len(va)

    print(f"model.generate whole-seq : {acc(g):.4f}")
    print(f"manual loop  whole-seq   : {acc(h):.4f}")

    # And teacher forcing, for reference, on the same rows.
    gold = torch.tensor([tok.encode(e["ids"], max_len=a["max_seq_len"]) for e in va], device="cuda")
    with torch.no_grad():
        pred_tf = model(im, gold[:, :-1]).argmax(-1)
    tgt = gold[:, 1:]
    live = tgt != tok.pad_id
    print(f"teacher-forced whole-seq : {float(((pred_tf == tgt) | ~live).all(dim=1).float().mean()):.4f}")

    diff = (~ok_g).nonzero().flatten().tolist()
    if diff:
        b = diff[0]
        print(f"\nfirst differing row {b}: gold {va[b]['ids']}")
        print(f"  generate {tok.decode(g[b].tolist(), strip_special=True)}")
        print(f"  manual   {tok.decode(h[b].tolist(), strip_special=True)}")


if __name__ == "__main__":
    main()
