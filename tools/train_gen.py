"""Generative image -> IDS training with an Ext J hold-out.

This is the only formulation that meets the requirement: the model *writes* the
IDS string itself, so it can name characters that have no entry anywhere.  No
candidate list is used at any point.

What is measured
----------------
``extj_char``  fraction of held-out Ext J images whose generated IDS parses to
               the correct character.  Trained on Basic..Ext I only.

Decoding is beam search (``--beam``), because greedy decoding compounds a single
early mistake through the whole sequence and beam search is the cheapest fix
that stays purely generative.

Usage::

    python -m tools.train_gen --epochs 8 --beam 5
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import _tree_similarity, parse_node
from model.model import IDSOCRModel
from model.tokenizer import IDSTokenizer
from tools.target_set import target_set

EXTJ = (0x323B0, 0x3347F)


def is_extj(ch: str) -> bool:
    return bool(ch) and EXTJ[0] <= ord(ch[0]) <= EXTJ[1]


def _trim_pad(ids: list[int], pad_id: int) -> list[int]:
    """``IDSTokenizer.encode`` pads to ``max_len``; recover the real length."""
    n = len(ids)
    while n > 0 and ids[n - 1] == pad_id:
        n -= 1
    return ids[:n]


class TargetPool:
    """The set of valid IDS descriptions for every training glyph.

    ``T(x)`` is a *set*, not a single string: ``树`` is equally well written
    ``⿰木d对``, ``⿰权寸`` or ``⿲木又d寸``.  Training against one arbitrary member
    teaches the model to suppress the others, which is exactly backwards.
    We keep the ``cap`` shortest representatives (the compact, natural
    descriptions) and score ``p(T(x))`` instead of ``p(t0)``.
    """

    def __init__(
        self,
        rows: list[dict],
        tok: IDSTokenizer,
        cap: int,
        max_len: int,
        pad_id: int,
        cache_path: Path | None = None,
    ):
        labels: dict[str, list[str]] = {}
        for e in rows:
            labels.setdefault(e["ids"], [])

        cache: dict[str, list[str]] = {}
        if cache_path and cache_path.exists():
            try:
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                cache = {}

        t0 = time.time()
        missing = 0
        for lab in labels:
            vs = cache.get(lab)
            if vs is None:
                vs = list(target_set(lab, cap))[:cap] or [lab]
                cache[lab] = vs
                missing += 1
            labels[lab] = vs
        print(
            f"target pool built: {len(labels)} distinct labels "
            f"({missing} new, {time.time()-t0:.0f}s)",
            flush=True,
        )
        if cache_path and missing:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

        enc_cache: dict[str, list[list[int]]] = {}
        for lab, vs in labels.items():
            enc_cache[lab] = [_trim_pad(tok.encode(v, max_len=max_len), tok.pad_id) for v in vs]

        self.token: list[list[list[int]]] = [enc_cache[e["ids"]] for e in rows]
        self.count = [len(t) for t in self.token]
        self.P = max(self.count)
        self.L = max(len(s) for tl in self.token for s in tl)
        self.pad = pad_id

    def __len__(self) -> int:
        return len(self.token)

    def get(self, i: int, j: int):
        t = self.token[i][j]
        return t, len(t)


class GlyphDS(Dataset):
    def __init__(
        self,
        rows: list[dict],
        img_dir: Path,
        tokenizer,
        size: int,
        max_len: int,
        train: bool,
        pool: TargetPool | None = None,
    ):
        self.rows = rows
        self.img_dir = img_dir
        self.tok = tokenizer
        self.max_len = max_len
        self.pool = pool
        if train:
            self.tf = transforms.Compose(
                [
                    transforms.RandomAffine(degrees=6, translate=(0.05, 0.05), scale=(0.92, 1.08)),
                    transforms.RandomPerspective(distortion_scale=0.06, p=0.3),
                    transforms.Resize((size, size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5], std=[0.5]),
                ]
            )
        else:
            self.tf = transforms.Compose(
                [
                    transforms.Resize((size, size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5], std=[0.5]),
                ]
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        e = self.rows[i]
        img = Image.open(self.img_dir / e["file"]).convert("L")
        ids = self.tok.encode(e["ids"], max_len=self.max_len)
        item = {"image": self.tf(img), "tokens": torch.tensor(ids, dtype=torch.long), "index": i}
        if self.pool is not None:
            p = self.pool
            buf = torch.full((p.P, p.L), p.pad, dtype=torch.long)
            lens = torch.ones(p.P, dtype=torch.long)
            for j in range(p.count[i]):
                t, ln = p.get(i, j)
                buf[j, :ln] = torch.tensor(t, dtype=torch.long)
                lens[j] = ln
            item["pool"] = buf
            item["pool_lens"] = lens
            item["pool_n"] = p.count[i]
        return item


def marginal_loss(logp: torch.Tensor, pool_n: torch.Tensor, k: int) -> torch.Tensor:
    """``-log sum_{t in T(x)} p(t)`` estimated from *k* sampled members.

    ``mean_k p(t_k)`` is unbiased for ``mean_T p(t)``, so
    ``log(mean_k p) + log|T|`` estimates ``log sum_T p``.
    """
    log_mean = torch.logsumexp(logp, dim=1) - math.log(k)  # log(mean over samples)
    return -(log_mean + torch.log(pool_n.float()))  # + log|T|


def _marginal_step(model, pool: TargetPool, batch, images, tok, k: int, device) -> torch.Tensor:
    """One training step over the equivalence class of each glyph."""
    B = images.shape[0]
    pool_tok = batch["pool"].to(device)
    pool_len = batch["pool_lens"].to(device)
    pool_n = batch["pool_n"].to(device)

    pick = (torch.rand(B, k, device=device) * pool_n[:, None].float()).long()
    pick = pick.clamp(max=pool.P - 1)

    sel = torch.gather(
        pool_tok, 1, pick[:, :, None].expand(B, k, pool_tok.shape[-1])
    )  # (B, k, L)
    lens = torch.gather(pool_len, 1, pick)  # (B, k)

    flat = sel.reshape(B * k, -1)
    flat_len = lens.reshape(B * k)
    L = max(1, int(flat_len.max().item()))
    if flat.shape[1] < L + 1:
        flat = F.pad(flat, (0, L + 1 - flat.shape[1]), value=tok.pad_id)

    Bk = B * k
    ar = torch.arange(L, device=device)[None, :]
    rows = torch.arange(Bk, device=device)
    live = ar < flat_len[:, None]  # (Bk, L)

    inp = torch.full((Bk, L), tok.pad_id, dtype=torch.long, device=device)
    inp[:, 0] = tok.bos_id
    if L > 1:
        inp[:, 1:] = flat[:, : L - 1]
    inp = torch.where((ar == 0) | live, inp, torch.full_like(inp, tok.pad_id))

    tgt = flat[:, 1 : L + 1].clone()
    tgt = torch.where(live, tgt, torch.full_like(tgt, tok.pad_id))
    tgt[rows, flat_len - 1] = tok.eos_id
    mask = live.float()

    mem = model.encoder(images).repeat_interleave(k, dim=0)  # (B*k, N, D)
    logits = model.decoder(inp, mem)
    nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none"
    ).view(B * k, L)
    logp = -(nll * mask).sum(dim=1).view(B, k)
    return marginal_loss(logp, pool_n, k).mean()


@torch.no_grad()
def beam_decode(model, images, bos: int, eos: int, beam: int = 5, max_len: int = 64) -> list[list[int]]:
    """Beam search over the model's own outputs (purely generative)."""
    B = images.shape[0]
    memory = model.encoder(images)  # (B, N, D)
    # expand memory for beam search
    mem = memory.repeat_interleave(beam, dim=0)
    seq = torch.full((B * beam, 1), bos, dtype=torch.long, device=images.device)
    scores = torch.full((B * beam,), -1e9, device=images.device)
    scores[::beam] = 0.0
    finished: list[tuple[float, list[int]]] = []
    alive = torch.ones(B * beam, dtype=torch.bool, device=images.device)

    for step in range(max_len - 1):
        T = seq.shape[1]
        x = model.decoder.token_embed(seq) + model.decoder.pos_embed[:, :T, :]
        mask = model.decoder._causal_mask(T, images.device)
        for block in model.decoder.blocks:
            x = block(x, mem, self_mask=mask)
        logits = model.decoder.lm_head(model.decoder.norm(x))[:, -1, :]
        logp = torch.log_softmax(logits, dim=-1)

        cand = scores.unsqueeze(1) + logp  # (B*beam, V)
        cand[~alive] = -1e9
        # per-image beam selection
        cand = cand.view(B, beam * cand.shape[1])
        topk_s, topk_i = cand.topk(beam, dim=1)
        parent = torch.div(topk_i, logp.shape[1], rounding_mode="floor")
        token = topk_i % logp.shape[1]

        new_seq = torch.empty((B, beam, T + 1), dtype=torch.long, device=images.device)
        for b in range(B):
            base = b * beam
            for k in range(beam):
                new_seq[b, k, :T] = seq[base + parent[b, k]]
                new_seq[b, k, T] = token[b, k]
        seq = new_seq.view(B * beam, T + 1)
        scores = topk_s.view(B * beam)
        alive = (seq[:, -1] != eos)

        if not alive.any() or seq.shape[1] >= max_len:
            break

    # pick the best finished (or best overall) hypothesis per image
    out: list[list[int]] = []
    seqv = seq.view(B, beam, -1).cpu()
    scv = scores.view(B, beam).cpu()
    for b in range(B):
        best_k, best_s = 0, -1e18
        for k in range(beam):
            s = seqv[b, k].tolist()
            has_eos = eos in s
            # prefer hypotheses that terminate; penalise unfinished ones
            sc = float(scv[b, k]) if has_eos else float(scv[b, k]) - 5.0
            if sc > best_s:
                best_s, best_k = sc, k
        s = seqv[b, best_k].tolist()
        if eos in s:
            s = s[: s.index(eos) + 1]
        out.append(s)
    return out


def _same_glyph(pred: str, gold: str, gold_set: set[str]) -> bool:
    """True if *pred* describes the same glyph as *gold*, however it is written.

    An exact string match is the strictest form; membership in the equivalence
    class catches re-bracketing and re-granularity; tree similarity is the last
    resort for variant-suffix differences.
    """
    if pred == gold or pred in gold_set:
        return True
    try:
        return _tree_similarity(parse_node(pred), parse_node(gold)) >= 0.9999
    except Exception:  # noqa: BLE001
        return False


@torch.no_grad()
def eval_extj(
    model, loader, tokenizer, device, beam: int, max_len: int, limit: int = 0
) -> tuple[float, float, int]:
    """Return (strict char accuracy, equivalence char accuracy, n)."""
    model.eval()
    strict = equiv = total = 0
    for batch in loader:
        images = batch["image"].to(device)
        tokens = batch["tokens"]
        seqs = beam_decode(model, images, tokenizer.bos_id, tokenizer.eos_id, beam, max_len)
        for row, tok_row in zip(seqs, tokens):
            pred = tokenizer.decode(row, strip_special=True)
            gold = tokenizer.decode(tok_row.tolist(), strip_special=True)
            total += 1
            if pred == gold:
                strict += 1
                equiv += 1
            elif _same_glyph(pred, gold, set(target_set(gold, 32))):
                equiv += 1
        if limit and total >= limit:
            break
    return strict / max(1, total), equiv / max(1, total), total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=96)
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--enc-depth", type=int, default=4)
    ap.add_argument("--dec-depth", type=int, default=4)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--eval-samples", type=int, default=400)
    ap.add_argument("--beam", type=int, default=5, help="Beam width used for the Ext J metric")
    ap.add_argument("--eval-every", type=int, default=1, help="Epochs between Ext J evaluations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-dir", default="checkpoints")
    ap.add_argument("--run-name", default="gen_extj")
    ap.add_argument("--multi-ref", type=int, default=4,
                    help="k valid IDS descriptions sampled per glyph for the marginal loss (1 = old single-target CE)")
    ap.add_argument("--multi-ref-cap", type=int, default=8,
                    help="|T(x)|: how many valid descriptions are kept per glyph")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    root = Path(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    rows = [json.loads(ln) for ln in (root / args.labels).read_text(encoding="utf-8").splitlines() if ln]
    # The whole point is generalisation to Ext J: keep it out of training entirely.
    train_rows = [e for e in rows if e.get("ids") and e.get("composed") and not is_extj(e["composed"])]
    random.Random(args.seed).shuffle(train_rows)
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    val_rows = train_rows[int(len(train_rows) * 0.97) :]
    train_rows = train_rows[: int(len(train_rows) * 0.97)]

    hold_rows = [
        json.loads(ln)
        for ln in (root / args.holdout_labels).read_text(encoding="utf-8").splitlines()
        if ln
    ]
    print(f"train {len(train_rows)}  val {len(val_rows)}  extj {len(hold_rows)}")

    tok = IDSTokenizer.from_labels(e["ids"] for e in train_rows)
    vocab_path = Path(args.save_dir) / f"{args.run_name}_vocab.txt"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save_vocab(vocab_path)
    print(f"vocab {tok.vocab_size} -> {vocab_path}")

    train_ds = GlyphDS(train_rows, root / "images", tok, args.image_size, args.max_seq_len, True)
    val_ds = GlyphDS(val_rows, root / "images", tok, args.image_size, args.max_seq_len, False)
    ho_ds = GlyphDS(hold_rows[: args.eval_samples], root / "images", tok, args.image_size, args.max_seq_len, False)

    if args.multi_ref > 1:
        pool = TargetPool(
            train_rows,
            tok,
            args.multi_ref_cap,
            args.max_seq_len,
            tok.pad_id,
            Path(args.save_dir) / "target_pool_cache.json",
        )
        train_ds.pool = pool
        sizes = pool.count
        sizes_sorted = sorted(sizes)
        print(
            f"|T| mean={sum(sizes)/len(sizes):.1f} "
            f"median={sizes_sorted[len(sizes)//2]} max={max(sizes)} "
            f"P={pool.P} L={pool.L} (k={args.multi_ref})",
            flush=True,
        )
    else:
        pool = None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True, pin_memory=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 4, shuffle=False, num_workers=2)
    ho_loader = DataLoader(ho_ds, batch_size=max(8, args.batch_size // 2), shuffle=False, num_workers=2)

    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        img_size=args.image_size,
        embed_dim=args.embed_dim,
        enc_depth=args.enc_depth,
        dec_depth=args.dec_depth,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
    ).to(device)
    print(f"params {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    def lr_at(step: int) -> float:
        warm = 500
        if step < warm:
            return step / max(1, warm)
        p = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        nb = 0
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            tokens = batch["tokens"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if pool is None:
                inp, tgt = tokens[:, :-1], tokens[:, 1:]
                logits = model(images, inp)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=tok.pad_id
                )
            else:
                loss = _marginal_step(model, pool, batch, images, tok, args.multi_ref, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run += loss.item()
            nb += 1
            if nb % 100 == 0:
                print(f"  e{epoch} {nb}/{len(train_loader)} loss {run/nb:.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)", flush=True)
        print(f"epoch {epoch}: train loss {run/max(1,nb):.4f} ({time.time()-t0:.0f}s)", flush=True)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            vl = 0.0
            vn = 0
            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(device)
                    tokens = batch["tokens"].to(device)
                    inp, tgt = tokens[:, :-1], tokens[:, 1:]
                    logits = model(images, inp)
                    vl += F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=tok.pad_id
                    ).item()
                    vn += 1
            strict, acc, n = eval_extj(model, ho_loader, tok, device, args.beam, args.max_seq_len)
            print(
                f"  val loss {vl/max(1,vn):.4f} | EXT J char acc (beam {args.beam}) "
                f"{acc:.4f} [strict {strict:.4f}] on {n}",
                flush=True,
            )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_size": tok.vocab_size,
                    "args": vars(args),
                    "extj_acc": acc,
                    "epoch": epoch,
                },
                Path(args.save_dir) / f"{args.run_name}_last.pt",
            )

    print("done")


if __name__ == "__main__":
    main()
