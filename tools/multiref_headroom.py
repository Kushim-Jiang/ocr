"""Would training on *every* equivalent decomposition of a glyph help? Measure first.

The proposal is to replace the single training target with the whole equivalence
class ``T(x)`` (``--multi-ref K``, which implements ``-log sum_{t in T} p(t)``).
Before spending a 2x-cost training run, this measures the three quantities that
decide whether there is anything to win.

1. **How big is the class, and what is in it?**
   ``T(x)`` has two different kinds of member, and only one of them is new
   information:

   * *bracketing* variants (``⿰木⿰又寸`` vs ``⿲木又寸``) -- already collapsed by
     ``--canon-labels``, so adding them back re-opens a distinction the metric
     cannot see;
   * *granularity* variants (``⿰木对`` vs ``⿰木⿰又寸``) -- a different *length*,
     which is the only kind that can change how hard the sequence is to generate.

2. **Is the stored target harder than the best member?**
   Teacher-forced ``log p(t)`` for every member: if the model already scores some
   other member far higher, CE is spending capacity suppressing the answer it
   would rather write.  Careful: where the model merely *prefers* another valid
   member, the metric already credits it -- that is not headroom.  The headroom is
   the **length** difference, because a shorter valid sequence has fewer positions
   at which to compound an error (``free-running ~ token_acc ** L``).

3. **What would shortening buy?** Reported both in tokens and as the sequence
   accuracy implied by the measured per-token accuracy, so the size of the prize
   is explicit rather than assumed.

Nothing here trains anything; it is a teacher-forced pass over a few hundred rows.

Usage::

    python -m tools.multiref_headroom --checkpoint temp/gen/style1_best.pt --n 200
    python -m tools.multiref_headroom --split train --n 200
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel, model_kwargs_from_checkpoint
from model.tokenizer import IDSTokenizer
from tools.target_set import canonical_form, target_set
from tools.train_gen import _expressible, _trim_pad

EXTJ = (0x323B0, 0x3347F)


def members(
    label: str, tok: IDSTokenizer, cap: int = 8, raw_cap: int = 64
) -> list[str]:
    """Expressible members of ``T(label)``, shortest first -- as ``TargetPool`` builds it.

    The ordering matters: ``target_set`` admits candidates shortest-first, so a
    cap keeps the *contracted* (shortest) members and discards the deeply expanded
    ones.  That is the opposite of what one might assume, and it is what makes the
    pool useful -- the long forms are the hard ones to generate.
    """
    unk = tok._token_to_id.get("<UNK>", -1)
    out: list[str] = []
    for cand in target_set(label, raw_cap):
        if _expressible(tok, cand, unk):
            out.append(cand)
        if len(out) >= cap:
            break
    if label not in out:
        out.insert(0, label)
    return out


@torch.no_grad()
def tf_logps(
    model, memory: torch.Tensor, seqs: list[list[int]], device, pad_id: int, block: int = 64
) -> list[tuple[float, float, int]]:
    """Teacher-forced ``(log p(seq|image), per-token accuracy, tokens)`` per sequence.

    ``memory`` is ``(1, N, D)``.  Sequences are padded into blocks; ``pad`` is
    ignored by the loss and only follows ``<EOS>``, so padding cannot change a
    real logit -- the same argument ``TrimCollate`` relies on.
    """
    out: list[tuple[float, float, int]] = []
    for start in range(0, len(seqs), block):
        part = seqs[start : start + block]
        width = max(len(s) for s in part) - 1
        pad = pad_id
        inp = torch.full((len(part), width), pad, dtype=torch.long, device=device)
        tgt = torch.full((len(part), width), pad, dtype=torch.long, device=device)
        live = torch.zeros((len(part), width), dtype=torch.bool, device=device)
        for row, s in enumerate(part):
            inp[row, : len(s) - 1] = torch.tensor(s[:-1], device=device)
            tgt[row, : len(s) - 1] = torch.tensor(s[1:], device=device)
            live[row, : len(s) - 1] = True
        logits = model.decoder(inp, memory.expand(len(part), -1, -1))
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
        ).view(len(part), -1)
        seq_lp = -(nll * live).sum(dim=1)
        for row in range(len(part)):
            toks = max(1, int(live[row].sum()))
            acc = float(((logits[row].argmax(-1) == tgt[row]) & live[row]).sum()) / toks
            out.append((float(seq_lp[row]), acc, toks))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="temp/gen/style1_best.pt")
    ap.add_argument("--split", choices=["extj", "train", "val"], default="extj")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cap", type=int, default=8, help="same default as --multi-ref-cap")
    ap.add_argument("--device", default="", help="'' = cuda when available")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    a = ck.get("args") or {}
    tok = IDSTokenizer.load_vocab(Path("temp/gen/s1_vocab.txt"))
    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        **model_kwargs_from_checkpoint(ck),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    size = a.get("image_size", 128)
    max_len = a.get("max_seq_len", 96)
    root = Path("data_hi")
    if args.split == "extj":
        rows = [
            json.loads(line)
            for line in (root / "labels_extj.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ][: args.n]
    else:
        import random

        rows = [
            json.loads(line)
            for line in (root / "labels_c150.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        rows = [r for r in rows if r.get("ids") and r.get("composed")
                and not (EXTJ[0] <= ord(r["composed"][0]) <= EXTJ[1])]
        random.Random(11).shuffle(rows)
        cut = int(len(rows) * 0.97)
        rows = rows[:cut] if args.split == "train" else rows[cut:]
        rows = rows[: args.n]

    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    sizes, saved, gains = [], [], []
    canon_same, pref_short, n_multi = 0, 0, 0
    len_stored, len_pref, len_min, tok_acc_by_len = [], [], [], []
    bracket_only = 0
    total_members = 0
    short_raw, short_writable, dropped_short = 0, 0, 0

    with torch.no_grad():
        for i, r in enumerate(rows):
            label = r["ids"]
            ms = members(label, tok, args.cap)
            sizes.append(len(ms))
            total_members += len(ms)
            if len(ms) > 1:
                n_multi += 1
            canon = canonical_form(label)
            for m in ms:
                if canonical_form(m) == canon:
                    bracket_only += 1

            seqs = [_trim_pad(tok.encode(m, max_len=max_len), tok.pad_id) for m in ms]
            img = tf(Image.open(root / "images" / r["file"]).convert("L"))[None].to(device)
            res = tf_logps(model, model.encoder(img), seqs, device, tok.pad_id)
            lps = [x[0] for x in res]
            lens = [len(s) for s in seqs]

            stored_idx = ms.index(label) if label in ms else 0
            best = max(range(len(ms)), key=lambda j: lps[j])
            len_stored.append(lens[stored_idx])
            len_pref.append(lens[best])
            len_min.append(min(lens))
            saved.append(lens[stored_idx] - min(lens))
            gains.append(lps[best] - lps[stored_idx])
            if best == stored_idx:
                canon_same += 1
            elif lens[best] < lens[stored_idx]:
                pref_short += 1
            tok_acc_by_len.append(res[stored_idx][1])

            # The decisive question for shortening: do *shorter* descriptions
            # exist, and can the model write them?  ``_expressible`` drops any
            # candidate with a symbol outside the vocabulary, and the whole point
            # of contraction is to replace a subtree with a character -- almost
            # all of which are outside the component alphabet.
            stored_len = lens[stored_idx]
            full = list(target_set(label, 64))
            full_lens = [len(_trim_pad(tok.encode(m, max_len=max_len), tok.pad_id)) for m in full]
            shorter = [m for m, ln in zip(full, full_lens)
                       if ln < stored_len and canonical_form(m) != canon]
            if shorter:
                short_raw += 1
                writable = [m for m in shorter if m in ms]
                if writable:
                    short_writable += 1
                else:
                    dropped_short += 1
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)

    n = len(rows)
    print(f"\ncheckpoint {args.checkpoint}  split {args.split}  n {n}  cap {args.cap}")
    print(f"expressible |T|   mean {statistics.mean(sizes):.2f}  "
          f"median {statistics.median(sizes)}  max {max(sizes)}  "
          f"{n_multi}/{n} glyphs admit >1")
    print(f"members that differ only in bracketing (metric-invisible): "
          f"{bracket_only}/{total_members} = {bracket_only / total_members:.3f}")
    print(f"\ntokens per target   stored {statistics.mean(len_stored):.2f}  "
          f"shortest writable member {statistics.mean(len_min):.2f}  "
          f"longest possible saving {statistics.mean(saved):+.2f}")
    print(f"rows with a *shorter* valid description at all: {short_raw}/{n} = "
          f"{short_raw / n:.3f}")
    print(f"  ...of which the model can write one: {short_writable}/{n} = "
          f"{short_writable / n:.3f}")
    print(f"  ...short ones all dropped by the vocabulary filter: {dropped_short}/{n} = "
          f"{dropped_short / n:.3f}")
    print(f"rows where the model prefers a *shorter* member: {pref_short}/{n} = "
          f"{pref_short / n:.3f}")
    print(f"rows where the stored target is already the argmax: {canon_same}/{n} = "
          f"{canon_same / n:.3f}")
    print(f"teacher-forced logp gap (best member - stored): mean {statistics.mean(gains):+.3f} "
          f"nats, median {statistics.median(gains):+.3f}")
    print(f"teacher-forced per-token accuracy on the stored target: "
          f"{statistics.mean(tok_acc_by_len):.4f}")

    acc = statistics.mean(tok_acc_by_len)
    ls, lm = statistics.mean(len_stored), statistics.mean(len_min)
    print(f"\ncompounding estimate: token_acc**L -> stored {acc ** ls:.4f} vs "
          f"shortest-writable {acc ** lm:.4f}  (delta {(acc ** lm - acc ** ls) * 100:+.2f} points)")
    print("This is an upper bound on the shortening effect, not a prediction: it assumes the "
          "per-token accuracy transfers to a different target, and it ignores that a shorter "
          "member may use rarer tokens.")


if __name__ == "__main__":
    main()
