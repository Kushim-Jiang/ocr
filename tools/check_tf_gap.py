"""One consistent measurement of the teacher-forcing / free-running gap.

Earlier checks mixed two different metrics -- token-level agreement against the
gold sequence and string-level agreement after decoding and canonicalisation --
and reached contradictory conclusions (1.0000 vs 0.7650 on overlapping samples).
This computes everything the same way, on one set of images:

  tf_token   per-token accuracy of argmax given the true prefix
  tf_seq     fraction of sequences whose every token matches, given the true prefix
  free_token per-token agreement of the greedily generated sequence with gold
  free_seq   fraction of greedily generated sequences that decode to the gold glyph
  tf_str     string-level accuracy of the teacher-forced argmax sequence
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
    va = [dict(e, ids=canonical_form(e["ids"])) for e in rows[int(len(rows) * 0.97) :][:300]]

    tfm = transforms.Compose([
        transforms.Resize((a["image_size"], a["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    im = torch.stack(
        [tfm(Image.open("data_codecharts/images/" + e["file"]).convert("L")) for e in va]
    ).cuda()
    gold = torch.tensor([tok.encode(e["ids"], max_len=a["max_seq_len"]) for e in va], device="cuda")

    with torch.no_grad():
        tf_pred = model(im, gold[:, :-1]).argmax(-1)
        free = model.generate(im, max_len=a["max_seq_len"])

    tgt = gold[:, 1:]
    live = tgt != tok.pad_id
    tf_tok = ((tf_pred == tgt) & live).sum().item() / live.sum().item()
    tf_seq = (((tf_pred == tgt) | ~live).all(dim=1)).float().mean().item()

    # free-running: compare only the first len(gold)-1 generated tokens
    n = tgt.shape[1]
    gen = torch.full_like(gold, tok.pad_id)
    gen[:, :1] = tok.bos_id
    m = min(n, free.shape[1] - 1)
    gen[:, 1 : m + 1] = free[:, 1 : m + 1]
    free_tok = ((gen[:, 1 : n + 1] == tgt) & live).sum().item() / live.sum().item()

    def to_str(ids: list[int]) -> str:
        """Decode, stopping at the first EOS.

        Padding must be cut here.  An earlier version compared the full padded
        prediction against the padded gold and reported 0.7667 string accuracy
        beside 0.9933 sequence accuracy -- the two numbers were measuring
        different things, and the apparent "compounding gap" was that artefact.
        """
        out = []
        for t in ids:
            name = tok._id_to_token.get(t, "<UNK>")
            if name == "<EOS>":
                break
            if name in ("<BOS>", "<PAD>"):
                continue
            out.append(name)
        return "".join(out)

    tf_str = sum(
        1 for row, e in zip(tf_pred, va)
        if canonical_form(to_str(row.tolist())) == canonical_form(e["ids"])
    ) / len(va)
    free_str = sum(
        1 for row, e in zip(free, va)
        if canonical_form(to_str(row.tolist())) == canonical_form(e["ids"])
    ) / len(va)

    print(f"n = {len(va)} in-domain images")
    print(f"  tf_token   {tf_tok:.4f}   (argmax given the true prefix)")
    print(f"  tf_seq     {tf_seq:.4f}   (every token right given the true prefix)")
    print(f"  tf_str     {tf_str:.4f}   (same, decoded to a glyph)")
    print(f"  free_token {free_tok:.4f}   (greedy, token agreement)")
    print(f"  free_str   {free_str:.4f}   (greedy, decoded to a glyph)")
    print(f"  gap        {tf_seq - free_str:+.4f}")

    # Where does the first deviation happen, in relative position?
    firsts = []
    for g_row, t_row, l_row in zip(gen[:, 1 : n + 1], tgt, live):
        bad = ((g_row != t_row) & l_row).nonzero().flatten()
        if bad.numel():
            firsts.append(int(bad[0].item()))
    if firsts:
        firsts.sort()
        import collections

        c = collections.Counter(firsts)
        print(f"  first deviation position: median {firsts[len(firsts)//2]}, "
              f"most common {c.most_common(5)}")


if __name__ == "__main__":
    main()
