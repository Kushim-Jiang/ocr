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
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.data._utils.collate import default_collate
from torchvision import transforms
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.ids_geom import ROOT, prefix_boxes
from model.model import IDSOCRModel, load_generator_state
from model.tokenizer import IDSTokenizer
from tools.grammar_decode import IDC_ARITY, IdsGrammar, constrained_beam
from tools.target_set import canonical_form, same_glyph, target_set

EXTJ = (0x323B0, 0x3347F)


def is_extj(ch: str) -> bool:
    return bool(ch) and EXTJ[0] <= ord(ch[0]) <= EXTJ[1]


_STYLE_RE = re.compile(r"_([A-Za-z0-9]+)\.png$")


def style_tag(name: str) -> str:
    """The glyph-style family of a rendered image: ``G``, ``T``, ``V``, ``B``...

    The codechart renders carry a per-source suffix (mainland G, Taiwan T, Japan
    J, Korea K, Vietnam V, ...), and the style families are not distributed the
    same way in the training corpus and in Ext J.

    A row from ``--mix-labels`` is stored as ``images/<font>/<n>.png`` instead:
    its style *is* the typeface, so the parent directory is the tag.  Without
    this every font row would collapse into one anonymous ``?`` family and the
    style diagnostic would report a mix that does not exist.
    """
    m = _STYLE_RE.search(name)
    if m:
        return m.group(1)
    parts = name.replace("\\", "/").split("/")
    if len(parts) >= 2:
        return parts[-2]
    return "?"


def style_shares(rows: list[dict]) -> dict[str, float]:
    counts = Counter(style_tag(r["file"]) for r in rows)
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def style_weights(
    train_rows: list[dict],
    hold_rows: list[dict],
    lo: float = 0.3,
    hi: float = 4.0,
) -> list[float]:
    """Per-row sampling weights that move the training mix toward the holdout's.

    Measured on this data: Ext J is 22.5% ``V`` + 20.5% ``B``, while the training
    corpus is 5.3% + 1.3%, and the model is 10-15 points worse on exactly those
    two families -- on seen characters as well as unseen ones (``temp/style_diag.py``).
    That is a style prior, not a character-difficulty effect, so re-weighting the
    sampler is the direct fix.

    Weights are clipped: a family that is absent from the holdout keeps ``lo`` of
    its rows rather than being dropped (28% of the corpus is ``J``/``P``, which
    still teaches real variation), and a rare family cannot be repeated without
    bound, which is the catastrophic-forgetting failure this project already hit
    once when fine-tuning on a narrow subset.
    """
    tgt = style_shares(hold_rows)
    cur = style_shares(train_rows)
    return [
        min(hi, max(lo, tgt.get(style_tag(r["file"]), 0.0) / cur[style_tag(r["file"])]))
        for r in train_rows
    ]


def weighted_shares(shares: dict[str, float], weights_by_style: dict[str, float]) -> dict[str, float]:
    """The style mix a weighted sampler actually produces (proportional to w*p)."""
    mass = {k: shares[k] * weights_by_style.get(k, 0.0) for k in shares}
    total = sum(mass.values())
    return {k: v / total for k, v in mass.items()}


def load_weights_into(model, path: str, device, allow_shape_mismatch: bool = False) -> int:
    """Load parameters (not training state) from ``path`` into ``model``.

    Almost every parameter is independent of the image size: the patch
    convolution and the decoder have fixed shapes, so a checkpoint trained at 256
    memory tokens loads unchanged into a 1024-token model.  That is what makes a
    warm start at a higher resolution possible, and it is why ``--resume`` is the
    wrong tool: resuming also restores the optimiser, scheduler, step and epoch
    of the *old* run.

    With ``allow_shape_mismatch`` (``--init-partial``) a parameter that is absent
    from the checkpoint is treated like a shape change: it is reported and kept
    at its own initialisation.  Without that, a warm start could not add a
    parameter at all -- e.g. ``--enc-pos`` on a run trained without positions,
    where the 2-D table simply does not exist in the old file but must start from
    its initialisation rather than abort the run.

    ``allow_shape_mismatch`` exists for the one class of parameters that does
    depend on geometry: ``WAttn.rp`` and the shift masks are indexed by
    ``window_size``, so changing ``--enc-window`` changes their shape.  Without
    this, comparing windows means training from scratch -- twenty-plus epochs for
    a question that ought to cost four.  Mismatched tensors are *skipped and
    reported*, never silently kept at their random initialisation.

    Returns the number of tensors copied.  Raises when the checkpoint belongs to a
    different architecture instead of silently leaving layers uninitialised,
    unless the caller has explicitly allowed the mismatch.
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    state = ck.get("model_state_dict", ck)
    own = model.state_dict()
    skipped: list[str] = []
    if allow_shape_mismatch:
        keep = {}
        for k, v in state.items():
            if k in own and own[k].shape != v.shape:
                skipped.append(f"{k} {tuple(v.shape)} -> {tuple(own[k].shape)}")
                continue
            keep[k] = v
        state = keep
    missing, unexpected = model.load_state_dict(state, strict=False)
    if skipped:
        print(f"  shape-mismatched tensors re-initialised: {skipped}", flush=True)
    if allow_shape_mismatch:
        # A skipped tensor is legitimately "missing" from the loaded state; it is
        # not evidence of a different architecture.  A *new* parameter (absent
        # from the checkpoint entirely) is the same situation, and is reported
        # separately because "started from initialisation" is worth knowing.
        missing = [k for k in missing if k not in {s.split(" ")[0] for s in skipped}]
        if missing:
            print(f"  new tensors kept at initialisation: {sorted(missing)}", flush=True)
            missing = []
        if unexpected:
            # The mirror case: a checkpoint may carry tensors this architecture does
            # not have -- e.g. warm-starting the decoder plus a pretrained ViT means
            # the whole Swin encoder in the old file is unexpected.  Refusing here
            # would make `--enc-vit` impossible to warm-start at all.
            print(f"  unused checkpoint tensors: {sorted(unexpected)}", flush=True)
            unexpected = []
    if missing or unexpected:
        raise RuntimeError(
            f"{path} does not match this architecture: "
            f"missing {sorted(missing)} unexpected {sorted(unexpected)}"
        )
    return len(state)


def _trim_pad(ids: list[int], pad_id: int) -> list[int]:
    """``IDSTokenizer.encode`` pads to ``max_len``; recover the real length."""
    n = len(ids)
    while n > 0 and ids[n - 1] == pad_id:
        n -= 1
    return ids[:n]


def _expressible(tok, s: str, unk: int) -> bool:
    """Can the model *write* this string at all?

    ``IDSTokenizer.encode`` silently maps an unknown symbol to ``<UNK>``.  That
    is fine for robustness at inference but catastrophic for a training target:
    the equivalence class is built by contracting subtrees onto whole characters
    (``⿱丶丶`` -> ``⺀``, ``乂乂`` -> ``爻``), which are almost all outside the
    component alphabet.  Those "shorter, easier" candidates were therefore being
    encoded as ``<UNK>``, and the marginal loss -- which rewards piling mass onto
    whichever member is easiest -- actively taught the model to emit ``<UNK>``
    instead of a component.
    """
    try:
        return all(tok._token_to_id.get(t, unk) != unk for t in tok.tokenize(s))
    except Exception:  # noqa: BLE001
        return False


class TargetPool:
    """The set of valid IDS descriptions for every training glyph.

    ``T(x)`` is a *set*, not a single string: ``树`` is equally well written
    ``⿰木d对`` or, re-bracketed, ``⿰⿰木又d寸``.  Training against one arbitrary
    member teaches the model to suppress the others, which is exactly backwards.

    Two hard constraints on membership:

    * every candidate must be **expressible in the model's vocabulary** -- see
      ``_expressible``; a candidate with an unknown symbol is not a valid target,
      it is a corrupted one;
    * the canonical label itself is always kept, so the pool is never empty.

    ``cap`` therefore limits pool size *after* that filter, and the set is
    searched at a wider radius to compensate.
    """

    def __init__(
        self,
        rows: list[dict],
        tok: IDSTokenizer,
        cap: int,
        max_len: int,
        pad_id: int,
        cache_path: Path | None = None,
        granular_only: bool = False,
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
        # Search a wider radius than the pool size: most candidates generated
        # beyond the first couple are dropped by the vocabulary filter.
        raw_cap = max(cap * 8, 64)
        for lab in labels:
            vs = cache.get(lab)
            if vs is None:
                vs = list(target_set(lab, raw_cap))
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

        unk = tok._token_to_id.get("<UNK>", -1)
        canon_memo: dict[str, str] = {}

        def _canon(s: str) -> str:
            got = canon_memo.get(s)
            if got is None:
                got = canon_memo[s] = canonical_form(s)
            return got

        filtered: dict[str, list[str]] = {}
        dropped_bracket = 0
        dropped_dup = 0
        dropped_longer = 0

        def _key(s: str) -> str:
            """Canonical form of what the model can actually *emit* for ``s``."""
            enc = tok.encode(s, max_len=max_len)
            return _canon(tok.decode(_trim_pad(enc, pad_id), strip_special=True))

        for lab, raw in labels.items():
            keep: list[str] = []
            seen_enc: set[tuple[int, ...]] = set()
            lab_key = _key(lab)
            lab_len = len(_trim_pad(tok.encode(lab, max_len=max_len), pad_id))
            for v in [lab, *raw]:  # canonical label first, always expressible
                if len(keep) >= cap:
                    break
                if not _expressible(tok, v, unk):
                    continue
                # Dedup on the *encoded* sequence, before any other filter.  A
                # variant suffix the tokenizer does not keep (``尸.`` -> ``尸``)
                # encodes to the same ids as the plain form, so two different
                # strings can be one target.  Deduping on strings instead left
                # the pool counting the same ``p(t)`` twice -- and, worse,
                # defeated ``--multi-ref-granular``: bracketing members were
                # dropped first, so the suffix spellings that encode to exactly
                # those members looked new and were kept.
                enc = tuple(_trim_pad(tok.encode(v, max_len=max_len), pad_id))
                if enc in seen_enc:
                    dropped_dup += 1
                    continue
                seen_enc.add(enc)
                if granular_only and v != lab:
                    if _key(v) == lab_key:
                        # Same ink written with different bracketing.  Under
                        # ``--canon-labels`` the training target is already the
                        # normal form of exactly this class, and the metric
                        # cannot distinguish the members -- so these slots would
                        # teach a difference that earns nothing.  Measured: 38%
                        # of the writable class is bracketing-only.
                        dropped_bracket += 1
                        continue
                    if len(enc) > lab_len:
                        # Longer than the stored label.  Dropping the bracketing
                        # members promotes deeper *expansions* into the cap
                        # slots, which is the opposite of the point: the only
                        # way an alternative target can help is by being no
                        # harder to generate, and generation cost grows with
                        # sequence length.  Without this guard a smoke run kept
                        # members of 27 tokens where the label had 14.
                        dropped_longer += 1
                        continue
                keep.append(v)
            filtered[lab] = keep
        distinct = sum(1 for v in filtered.values() if len(v) > 1)
        print(
            f"  expressible pool: mean {sum(len(v) for v in filtered.values())/len(filtered):.2f}, "
            f"{distinct}/{len(filtered)} glyphs admit >1 writable description",
            flush=True,
        )
        if dropped_dup:
            print(f"  dropped {dropped_dup} members that encode identically to a kept one",
                  flush=True)
        if granular_only:
            print(f"  granularity-only: dropped {dropped_bracket} bracketing-only and "
                  f"{dropped_longer} longer-than-label candidates", flush=True)

        enc_cache: dict[str, list[list[int]]] = {}
        for lab, vs in filtered.items():
            enc_cache[lab] = [_trim_pad(tok.encode(v, max_len=max_len), tok.pad_id) for v in vs]
        for lab, encs in enc_cache.items():
            for ids in encs:
                assert unk not in ids, f"UNK leaked into a training target: {lab}"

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


class TrimCollate:
    """Pad targets only to the longest sequence *in this batch*.

    ``IDSTokenizer.encode`` pads every label to ``--max-seq-len`` (96) so that a
    default collate can stack them, but the mean IDS is about 14 tokens.  The
    decoder cross-attends to every memory token at every position, so a fixed 96
    makes it cross-attend 95 times when it needs about 14: with 1024 memory
    tokens that was ~75% of the step time.

    This is not an approximation.  Pads always follow ``<EOS>`` and the decoder
    is causal, so no real position can attend to one, and ``pad_id`` is ignored
    by the loss.  Trimming therefore leaves every real logit unchanged -- there
    is a test for exactly that (``test_trimmed_batch_leaves_real_logits_alone``).

    A class rather than a closure because DataLoader workers on Windows spawn and
    have to pickle it.
    """

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        longest = max([int((item["tokens"] != self.pad_id).sum()) for item in batch] + [1])
        return default_collate([{**item, "tokens": item["tokens"][:longest]} for item in batch])


def jitter_stroke_weight(x: torch.Tensor, p_thicken: float = 0.5) -> torch.Tensor:
    """Randomly thicken or thin the ink by one pixel, keeping the size.

    ``x`` is a normalised ``(1, H, W)`` tensor in [-1, 1] where ink is *dark*, so
    a 3x3 max-pool expands the background and erodes the ink; the same pool on
    ``-x`` thickens it.  Kept in the tensor domain (rather than as a PIL filter)
    because it then runs on the worker's CPU tensor and needs no re-encode.
    """
    kernel = 3
    if random.random() < p_thicken:
        return -F.max_pool2d(-x.unsqueeze(0), kernel, stride=1, padding=1).squeeze(0)
    return F.max_pool2d(x.unsqueeze(0), kernel, stride=1, padding=1).squeeze(0)


CROP_OPS: dict[str, tuple[int, str]] = {
    "⿰": (2, "h"),
    "⿱": (2, "v"),
    "⿲": (3, "h"),
    "⿳": (3, "v"),
}


def _ids_atoms(s: str) -> list[str]:
    """Split an IDS string into atoms.

    An atom is one ``#(...)`` chain token, or one codepoint optionally followed by a
    parameter group: the database writes operators such as ``⿻[1:]`` and
    ``⿻[l,b]``, where the bracket is a modifier on the operator rather than a
    separate symbol.  Splitting those off would make the operator unrecognisable
    and silently drop 23% of the training set.
    """
    out: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "#":
            j = s.find(")", i)
            if j < 0:
                raise ValueError(f"unbalanced bracket token in {s!r}")
            out.append(s[i : j + 1])
            i = j + 1
            continue
        j = i + 1
        if j < len(s) and s[j] == "[":
            k = s.find("]", j)
            if k < 0:
                raise ValueError(f"unbalanced parameter group in {s!r}")
            j = k + 1
        out.append(s[i:j])
        i = j
    return out


def _op_of(atom: str) -> str:
    """The operator character of an atom, without any ``[...]`` parameter."""
    return atom.split("[", 1)[0]


def _expr_end(atoms: list[str], i: int) -> int | None:
    """Index just past the IDS expression starting at ``i``, or None if malformed."""
    if i >= len(atoms):
        return None
    n = 0 if atoms[i].startswith("#") else IDC_ARITY.get(_op_of(atoms[i]), 0)
    if not n:
        return i + 1
    j = i + 1
    for _ in range(n):
        j = _expr_end(atoms, j)
        if j is None:
            return None
    return j


def split_top_operands(ids: str) -> tuple[str, list[str]] | None:
    """``⿰口木`` -> ``("⿰", ["口", "木"])``, for the geometrically clean operators.

    Only ⿰ ⿱ ⿲ ⿳ are accepted: those split the frame into halves or thirds with
    no overlap, so a component's pixels can be cut out exactly.  The enclosing
    operators (⿵ ⿴ ⿶ ⿷ ⿸ ⿹ ⿺) interleave two components in the same pixels, and
    guessing a box there would supervise the model with a crop that does not
    contain what its label says.  Returns None for anything else, including a
    malformed string or trailing junk after the operands.
    """
    at = _ids_atoms(ids)
    if not at or _op_of(at[0]) not in CROP_OPS:
        return None
    parts: list[str] = []
    i = 1
    for _ in range(CROP_OPS[_op_of(at[0])][0]):
        j = _expr_end(at, i)
        if j is None:
            return None
        parts.append("".join(at[i:j]))
        i = j
    if i != len(at):
        return None
    return _op_of(at[0]), parts


def _seam(profile: "np.ndarray", target: int, radius: int) -> int:
    """Index of the least-inked column/row near ``target``: the component boundary."""
    lo = max(1, target - radius)
    hi = min(len(profile) - 1, target + radius + 1)
    if hi <= lo:
        return target
    return lo + int(np.argmin(profile[lo:hi]))


def crop_operand(img: Image.Image, op: str, idx: int) -> Image.Image:
    """Cut component ``idx`` out of a rendered glyph, upscaled to its own frame.

    The point is resolution, not data volume: at 192 px a component of a
    three-part glyph is about 64 px, so a stroke is 2-4 px wide, and that is the
    measured error class -- the operator sequence is right in 38.6% of the misses
    and the *leaves* are wrong.  Feeding the component alone at full input size
    gives it the stroke resolution a whole glyph cannot have while staying the
    same kind of image.

    Boundaries are found from the ink profile rather than by cutting at 1/n of the
    frame: components are not equally wide (in ⿰舌乚 the left part takes about
    65%), so an equal cut chops a stroke in half and supervises the model with an
    image its label does not describe.  IDS renders leave a white seam between
    components, so the least-inked line near each expected boundary is the real
    one.
    """
    n, axis = CROP_OPS[op]
    ink = np.asarray(img.convert("L")) < 128
    if not ink.any():
        return img
    if axis == "h":
        profile = ink.sum(axis=0)
        span = np.flatnonzero(profile)
        lo, hi = int(span[0]), int(span[-1]) + 1
        length = hi - lo
    else:
        profile = ink.sum(axis=1)
        span = np.flatnonzero(profile)
        lo, hi = int(span[0]), int(span[-1]) + 1
        length = hi - lo
    radius = max(1, int(length / n * 0.25))
    edges = [lo]
    for k in range(1, n):
        edges.append(_seam(profile, lo + length * k // n, radius))
    edges.append(hi)
    a, b = edges[idx], edges[idx + 1]
    if b <= a:
        return img
    box = (a, 0, b, img.size[1]) if axis == "h" else (0, a, img.size[0], b)
    sub = img.crop(box)
    # Tighten inside the slice so the component fills one axis of the frame; then
    # pad to square with the background colour so the aspect ratio survives the
    # resize to (size, size) instead of being stretched.
    tight = ImageOps.invert(sub).getbbox()
    if tight:
        sub = sub.crop(tight)
    if sub.size[0] == 0 or sub.size[1] == 0:
        return img
    side = max(sub.size)
    canvas = Image.new(img.mode, (side, side), 255)
    canvas.paste(sub, ((side - sub.size[0]) // 2, (side - sub.size[1]) // 2))
    return canvas


def expand_crop_rows(
    rows: list[dict], tok, max_len: int, prob: float, seed: int = 0
) -> list[dict]:
    """Append component-crop rows, each supervised by the operand's own IDS.

    Rows are added rather than substituted so the whole-glyph distribution is
    untouched.  A row whose operand is not writable in the vocabulary is skipped:
    the crop would then have no valid target.
    """
    if prob <= 0.0:
        return rows
    rng = random.Random(seed)
    unk = tok._token_to_id.get("<UNK>", -1)
    out: list[dict] = []
    added = 0
    for e in rows:
        out.append(e)
        if rng.random() >= prob:
            continue
        split = split_top_operands(e["ids"])
        if split is None:
            continue
        op, parts = split
        idx = rng.randrange(len(parts))
        if unk in tok.encode(parts[idx], max_len=max_len):
            continue
        out.append({"file": e["file"], "ids": parts[idx], "crop": [op, idx]})
        added += 1
    print(f"crop augmentation: +{added} component rows "
          f"({added / max(len(rows), 1):.2%} of the training set)", flush=True)
    return out



def gs_normalize_image(im, size=128, pad=0.06):
    """GlyphStudio's crop-to-ink + 6% pad normalization (render_utils.py)."""
    from PIL import ImageOps
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im.convert("RGBA"))
        im = bg.convert("L")
    else:
        im = im.convert("L")
    a = np.asarray(im)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(border) < 127:
        im = ImageOps.invert(im)
    a = np.asarray(im)
    ys, xs = np.where(a < 200)
    if len(xs) < 3:
        return im.resize((size, size), Image.Resampling.BILINEAR)
    im = im.crop((int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)))
    inner = round(size * (1 - 2 * pad))
    im.thumbnail((inner, inner), Image.Resampling.LANCZOS)
    out = Image.new("L", (size, size), 255)
    out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return out


class BookAug:
    """Woodblock/scan degradations: ink bleed, erosion, low-res, paper noise, JPEG."""
    def __init__(self, p: float = 0.6):
        self.p = p
    def __call__(self, im):
        import io, random
        from PIL import ImageFilter
        if random.random() >= self.p:
            return im
        op = random.choice(["bleed", "erode", "lowres", "noise", "jpeg", "blur"])
        if op == "bleed":
            return im.filter(ImageFilter.MaxFilter(3))
        if op == "erode":
            return im.filter(ImageFilter.MinFilter(3))
        if op == "blur":
            return im.filter(ImageFilter.GaussianBlur(random.uniform(0.4, 1.2)))
        if op == "lowres":
            w, h = im.size
            f = random.uniform(0.45, 0.75)
            return im.resize((max(8, int(w * f)), max(8, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        if op == "noise":
            import numpy as np
            a = np.asarray(im, dtype=np.float32)
            a = np.clip(a + np.random.default_rng().normal(0, random.uniform(3, 10), a.shape), 0, 255)
            return Image.fromarray(a.astype(np.uint8), "L")
        buf = io.BytesIO()
        im.convert("L").save(buf, format="JPEG", quality=random.randint(25, 65))
        buf.seek(0)
        return Image.open(buf).convert("L")

class GlyphDS(Dataset):
    def __init__(
        self,
        rows: list[dict],
        img_dir: Path | list[Path],
        tokenizer,
        size: int,
        max_len: int,
        train: bool,
        pool: TargetPool | None = None,
        stroke_jitter: float = 0.0,
        with_bbox: bool = False,
        scale_lo: float = 0.92,
        scale_hi: float = 1.08,
        gs_normalize: bool = False,
        blur_hi: float = 1.2,
        book_aug: bool = False,
    ):
        self.rows = rows
        # One or more image roots.  The second root exists because the style-
        # diversity set is rendered once into its own directory (``--extra-images``
        # / ``--mix-labels``) instead of being copied next to the codecharts: 600k
        # images are several GB, and a copy would also make "which corpus is this
        # row from" unanswerable.
        self.img_dirs = [img_dir] if isinstance(img_dir, (str, Path)) else list(img_dir)
        self.tok = tokenizer
        self.max_len = max_len
        self.pool = pool
        # Stroke-weight jitter.  The style families in this data differ most
        # visibly in how heavy the strokes are (a Song face is thin, a Hei face is
        # thick), and the measured gap is now *image* variation rather than
        # character novelty: on res192, fit 0.9950 against in-domain 0.9400 for
        # unseen images of seen characters, while Ext J 0.9250 is nearly at
        # in-domain.  A one-pixel dilation or erosion is the cheapest way to make
        # the encoder indifferent to that axis, and unlike the style reweighting
        # experiment it changes the input rather than the sampling frequency.
        self.stroke_jitter = stroke_jitter if train else 0.0
        self.with_bbox = with_bbox
        self.size = size
        self.gs_normalize = gs_normalize
        self.blur_hi = blur_hi
        self.book_aug = book_aug
        if train:
            self.tf = transforms.Compose(
                [
                    transforms.RandomAffine(degrees=6, translate=(0.05, 0.05),
                                            scale=(scale_lo, scale_hi)),
                    transforms.RandomPerspective(distortion_scale=0.06, p=0.3),
                    transforms.GaussianBlur(3, sigma=(0.1, blur_hi)),
                    transforms.RandomAdjustSharpness(2.0, p=0.3),
                    transforms.RandomAutocontrast(p=0.3),
                    *([BookAug()] if book_aug else []),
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
        img = None
        for root in self.img_dirs:
            path = root / e["file"]
            if path.exists():
                img = Image.open(path).convert("L")
                break
        if img is None:
            raise FileNotFoundError(f"{e['file']} not found under {[str(d) for d in self.img_dirs]}")
        crop = e.get("crop")
        if crop:
            img = crop_operand(img, crop[0], crop[1])
        ids = self.tok.encode(e["ids"], max_len=self.max_len)
        if self.gs_normalize:
            arr = np.asarray(gs_normalize_image(img, self.size), dtype=np.float32)
            x = torch.from_numpy(arr / 127.5 - 1.0)[None]
        else:
            x = self.tf(img)
        if self.stroke_jitter > 0.0 and random.random() < self.stroke_jitter:
            x = jitter_stroke_weight(x)
        item = {"image": x, "tokens": torch.tensor(ids, dtype=torch.long), "index": i,
                "ids": e["ids"], "file": e["file"]}
        if self.with_bbox:
            # Where each written token belongs in the frame, from the gold prefix
            # (model/ids_geom.py).  Computed from the token strings, so it works for
            # every corpus without touching the label files.
            names = [self.tok._id_to_token[int(t)] for t in ids]
            drop = {self.tok.bos_id, self.tok.eos_id, self.tok.pad_id}
            keep = [n for n, t in zip(names, ids) if int(t) not in drop]
            boxes = prefix_boxes(keep)
            full = [ROOT] * len(ids)
            if keep:
                full[len(ids) - len(keep):] = boxes
            item["bbox"] = torch.tensor(full, dtype=torch.float)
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


def pool_memory(memory: torch.Tensor, k: int, grid: tuple[int, int] | None = None) -> torch.Tensor:
    """Average-pool the encoder memory k×k over its 2-D grid.

    The decoder cross-attends to every memory token at every step, which dominates
    the cost: one decode step takes 23.65 ms at 2,304 tokens and 6.60 ms at 576
    (measured on Ext J). Pooling by 2 costs 0.33 points of `vs_char` when applied
    to a model that trained without it, so it belongs in training rather than
    bolted on at inference.
    """
    if k < 2:
        return memory
    if grid is None:
        side = int(round(memory.shape[1] ** 0.5))
        if side * side != memory.shape[1]:
            return memory
        grid = (side, side)
    h, w = grid
    if h % k or w % k:
        return memory
    x = memory.transpose(1, 2).reshape(memory.shape[0], memory.shape[2], h, w)
    x = torch.nn.functional.avg_pool2d(x, k)
    return x.flatten(2).transpose(1, 2)


def encode(model, images: torch.Tensor, pool: int = 0) -> torch.Tensor:
    """Encoder output, optionally pooled.  Every call site goes through this."""
    memory = model.encoder(images)
    if pool >= 2:
        memory = pool_memory(memory, pool, getattr(model.encoder, "out_grid", None))
    return memory


_ACCEPT_MEMO: dict[tuple[str, str], bool] = {}


def _accept_memo(accept, pred: str, gold: str) -> bool:
    """Memoised ``accept(pred, gold)``.

    ``same_glyph`` expands every character through all dictionary paths, so it costs
    milliseconds; with K candidates per image and a batch of 40 it dominated the
    structured step (measured: 13.4 s/step).  The candidate strings of a cached run do
    not change between epochs, so the answer is a pure function of the pair and the
    table turns those milliseconds into a dict lookup after the first pass.
    """
    key = (gold, pred)
    hit = _ACCEPT_MEMO.get(key)
    if hit is None:
        hit = bool(accept(pred, gold))
        if len(_ACCEPT_MEMO) < 500_000:
            _ACCEPT_MEMO[key] = hit
    return hit


def _structured_step(
    model,
    images,
    golds: list[str],
    tok,
    device,
    cand_k: int = 4,
    margin: float = 0.5,
    len_alpha: float = 0.6,
    kl_beta: float = 1.0,
    accept=None,
    cached: list[list[str]] | None = None,
    diverse: bool = False,
    mem_pool: int = 0,
) -> tuple[torch.Tensor, dict]:
    """One step of the equivalence-aware structured loss.

    The equivalence relation is used as a *verifier over the model's own output*
    rather than as a list of pre-enumerated targets.  That distinction is what
    makes the loss able to reward a correct spelling nobody enumerated, and it is
    what turns "the right answer is in the beam but ranked second" into a
    gradient.

    ``accept(pred, gold) -> bool`` is injectable so the loss's behaviour can be
    tested without a trained model.

    ``cached`` supplies pre-decoded candidates per image, which removes the
    sequential decoding from the training step entirely.  The candidates are
    still the model's own output; they were just produced by an earlier set of
    weights.  Candidates move slowly, so this is a stale-but-cheap approximation
    of the same objective, and it is what makes the loss affordable at scale.
    """
    from tools.target_set import same_glyph as _accept

    # Only the built-in equivalence test is memoised.  A caller that injects its own
    # acceptor (tests, experiments) gets exactly one call per (image, candidate), which
    # is the documented contract.
    memo = accept is None
    accept = accept or _accept
    B = images.shape[0]
    tok_max = int(model.decoder.max_seq_len)
    was_training = model.training
    model.train()
    memory = encode(model, images, mem_pool)

    if cached is not None:
        # Never pad a missing candidate with the gold string: that would make the
        # row unconditionally accepted and quietly turn the hinge into `-log 1`.
        texts: list[list[str]] = [[t for t in row if t][:cand_k] for row in cached]
        flat_texts = [t for row in texts for t in row]
        tok_lists = [_trim_pad(tok.encode(t, max_len=model.decoder.max_seq_len), tok.pad_id) for t in flat_texts]
    else:
        # Candidates must be generated *with* dropout active, and scored under the
        # same conditions.  Generation under eval() and scoring under train() would
        # compare log-probabilities drawn from two different distributions, and the
        # hinge works on exactly that difference.
        cands = constrained_beam(
            model,
            images,
            tok._id_to_token,
            tok.bos_id,
            tok.eos_id,
            beam=cand_k,
            max_len=model.decoder.max_seq_len,
            grammar=IdsGrammar(tok._id_to_token, tok.eos_id),
            return_n=cand_k,
            memory=memory,
            diverse=diverse,
        )
        tok_lists = [c for row in cands for c in row]
        flat_texts = [tok.decode(c, strip_special=True) for c in tok_lists]

    logp = _score_candidates(
        model, memory.repeat_interleave(cand_k, 0), tok_lists, tok, tok.vocab_size,
        len_alpha=len_alpha,
    ).view(B, cand_k)
    if not was_training:
        model.eval()

    accepted = torch.zeros((B, cand_k), dtype=torch.bool, device=device)
    for b in range(B):
        for k in range(cand_k):
            pred = flat_texts[b * cand_k + k]
            if pred and (accept(pred, golds[b]) if not memo else _accept_memo(accept, pred, golds[b])):
                accepted[b, k] = True

    per_sample, has_pos = structural_margin_loss(logp, accepted, margin=margin)

    # Anchor the ranking objective to the labels with plain CE on the same memory.
    # Without it the margin term is free to move the whole distribution (measured:
    # 0.9344 -> 0.0850 in one epoch, because an un-normalised log-probability makes
    # shorter strings cheaper).  The anchor also gives every row a gradient,
    # including rows whose beam contained no accepted candidate.
    gids = torch.full((B, tok_max), tok.pad_id, dtype=torch.long, device=device)
    for i, g in enumerate(golds):
        enc = tok.encode(g, max_len=tok_max)[:tok_max]
        gids[i, : len(enc)] = torch.tensor(enc, dtype=torch.long, device=device)
    ginp, gtgt = gids[:, :-1], gids[:, 1:]
    ce = F.cross_entropy(
        model.decoder(ginp, memory).reshape(-1, tok.vocab_size),
        gtgt.reshape(-1),
        reduction="mean",
        ignore_index=tok.pad_id,
    )
    loss = per_sample.mean() + kl_beta * ce

    # No candidate was accepted: fall back to plain CE on the canonical label so
    # the step still carries signal instead of teaching nothing.
    if not bool(has_pos.all()):
        ids = torch.tensor(
            [tok.encode(g, max_len=model.decoder.max_seq_len) for g in golds],
            dtype=torch.long,
            device=device,
        )
        inp, tgt = ids[:, :-1], ids[:, 1:]
        ce = F.cross_entropy(
            model(images, inp).reshape(-1, tok.vocab_size),
            tgt.reshape(-1),
            reduction="none",
            ignore_index=tok.pad_id,
        ).view(B, -1).sum(dim=1)
        loss = torch.where(has_pos, per_sample, ce).mean()

    stats = {
        "accept_rate": float(accepted.float().mean()),
        "no_positive": int((~has_pos).sum()),
        "hinge_active": int((per_sample > 0).sum()),
    }
    return loss, stats


def marginal_loss(logp: torch.Tensor, pool_n: torch.Tensor, k: int) -> torch.Tensor:
    """``-log sum_{t in T(x)} p(t)`` estimated from *k* sampled members.

    ``mean_k p(t_k)`` is unbiased for ``mean_T p(t)``, so
    ``log(mean_k p) + log|T|`` estimates ``log sum_T p``.
    """
    log_mean = torch.logsumexp(logp, dim=1) - math.log(k)  # log(mean over samples)
    return -(log_mean + torch.log(pool_n.float()))  # + log|T|


def structural_margin_loss(logp: torch.Tensor, accepted: torch.Tensor, margin: float = 0.5):
    """Separate the best *accepted* candidate from the best *rejected* one.

    This is where the equivalence relation earns its keep.  Enumerating an
    equivalence class only lets the model pick among strings we thought of;
    judging the model's *own* candidates lets it pick among strings it thought
    of, which is where the correct alternative spellings actually live.

    Parameters
    ----------
    logp : (B, K)   sequence log-probability of each candidate under the model
    accepted : (B, K) bool   candidate is a correct IDS of the input glyph

    Returns
    -------
    loss : (B,) with ``relu(max_rejected - logsumexp_accepted + margin)`` where
           both sets are non-empty; ``-logsumexp_accepted`` where every candidate
           is accepted; ``0`` where none is (the caller substitutes plain CE).

    A hinge rather than a softmax-weighted error keeps the gradient sparse: once
    the best wrong answer is far enough below the best right one, that sample
    stops contributing, and the run does not spend steps re-winning arguments it
    has already won.

    A large *finite* sentinel is used rather than -inf: -inf would make
    ``isfinite`` useless as an emptiness test, and an ``inf`` sitting in the
    branch not selected by ``where`` still poisons the backward pass.  Emptiness
    is detected from the masks instead.
    """
    sentinel = -1e9
    pos_lse = torch.logsumexp(logp.masked_fill(~accepted, sentinel), dim=1)
    neg_max = logp.masked_fill(accepted, sentinel).max(dim=1).values

    has_pos = accepted.any(dim=1)
    has_neg = (~accepted).any(dim=1)

    hinge = torch.relu(neg_max - pos_lse + margin)
    push_up = -pos_lse

    loss = torch.zeros_like(pos_lse)
    loss = torch.where(has_pos & has_neg, hinge, loss)
    loss = torch.where(has_pos & ~has_neg, push_up, loss)
    return loss, has_pos


def _score_candidates(
    model,
    memory: torch.Tensor,
    cands: list[list[int]],
    tok,
    vocab: int,
    len_alpha: float = 0.0,
) -> torch.Tensor:
    """Teacher-forced sequence log-probability of each candidate, with grad.

    Takes the encoder memory rather than raw images: the same image is scored
    against K candidates, and re-running the Swin encoder K times would multiply
    the dominant cost of the step by K for no benefit.
    """
    B = len(cands)
    width = max(1, max(len(c) for c in cands))
    padded = [c + [tok.pad_id] * (width - len(c)) for c in cands]
    ids = torch.tensor(padded, dtype=torch.long, device=memory.device)

    L = width - 1
    inp = torch.full((B, L), tok.pad_id, dtype=torch.long, device=memory.device)
    inp[:, 0] = tok.bos_id
    if L > 1:
        inp[:, 1:] = ids[:, : L - 1]
    tgt = ids[:, 1:]
    nll = F.cross_entropy(
        model.decoder(inp, memory).reshape(-1, vocab),
        tgt.reshape(-1),
        reduction="none",
        ignore_index=tok.pad_id,
    ).view(B, L)
    total = -nll.sum(dim=1)
    if len_alpha:
        # Un-normalised log-probability makes 'shorter' cheaper than 'correct':
        # measured, the margin objective collapsed a 0.9344 model to 0.0850 by
        # emitting ever shorter strings.  Dividing by L**alpha puts candidates of
        # different lengths on one scale (alpha = 1 is the usual length average).
        lens = torch.tensor([max(1, len(c)) for c in cands], dtype=torch.float,
                            device=total.device)
        total = total / lens.clamp(min=1.0).pow(len_alpha)
    return total


def _marginal_step(
    model, pool, batch, images, tok, k: int, device, pick: list[int] | None = None,
    mem_pool: int = 0,
) -> torch.Tensor:
    """One training step over the equivalence class of each glyph.

    ``pick`` exists for tests: it freezes which pool member each of the k slots
    uses, so the loss can be compared against a hand computation.
    """
    B = images.shape[0]
    if pick is not None:
        pool_n = batch["pool_n"].to(device)
        idx = torch.tensor([pick], device=device, dtype=torch.long).expand(B, k)
        rows = [[pool.get(b, int(idx[b, s])) for s in range(k)] for b in range(B)]
        flat_len = torch.tensor([[ln for _, ln in r] for r in rows], device=device).reshape(-1)
        width = max(max(ln for _, ln in r) for r in rows)
        flat = torch.full((B * k, width), tok.pad_id, dtype=torch.long, device=device)
        for b in range(B):
            for s in range(k):
                t, ln = rows[b][s]
                flat[b * k + s, :ln] = torch.tensor(t, dtype=torch.long, device=device)
    else:
        pool_tok = batch["pool"].to(device)
        pool_len = batch["pool_lens"].to(device)
        pool_n = batch["pool_n"].to(device)
        idx = (torch.rand(B, k, device=device) * pool_n[:, None].float()).long()
        idx = idx.clamp(max=pool.P - 1)
        sel = torch.gather(pool_tok, 1, idx[:, :, None].expand(B, k, pool_tok.shape[-1]))
        flat = sel.reshape(B * k, -1)
        flat_len = torch.gather(pool_len, 1, idx).reshape(B * k)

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

    mem = encode(model, images, mem_pool).repeat_interleave(k, dim=0)  # (B*k, N, D)
    logits = model.decoder(inp, mem)
    nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none"
    ).view(B * k, L)
    logp = -(nll * mask).sum(dim=1).view(B, k)
    return marginal_loss(logp, pool_n, k).mean()


@torch.no_grad()
def _teacher_forced_seq_acc(model, loader, tok, device, limit: int = 0) -> tuple[float, float]:
    """Whole-sequence exact accuracy when the true prefix is supplied.

    Compared against free-running accuracy this isolates *error compounding* from
    representation quality: a model that is 0.99 here and 0.75 when generating
    knows the answers and cannot return to the right path after one slip, which is
    a different problem with a different fix than an under-fit model.
    """
    model.eval()
    ok = total = 0
    tok_ok = tok_all = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            tokens = batch["tokens"].to(device)
            logits = model(images, tokens[:, :-1])
            pred = logits.argmax(dim=-1)
            tgt = tokens[:, 1:]
            live = tgt != tok.pad_id
            tok_ok += int(((pred == tgt) & live).sum())
            tok_all += int(live.sum())
            ok += int((((pred == tgt) | ~live).all(dim=1)).sum())
            total += images.shape[0]
            if limit and total >= limit:
                break
    return ok / max(1, total), tok_ok / max(1, tok_all)


@torch.no_grad()
def eval_split(
    model,
    loader,
    tokenizer,
    device,
    beam: int,
    max_len: int,
    limit: int = 0,
    len_alpha: float = 0.0,
    golds: list[str] | None = None,
    mem_pool: int = 0,
) -> dict:
    """Character accuracy of the top-1 parse, plus top-K hit rate.

    Two reference conventions are reported for every metric, because a number is
    meaningless without the string it was measured against and the two differ by
    up to 19 points on the same predictions (training report section 2.4):

    ``*_raw``  the stored label, as ``tools/eval_all.py`` and ``tools/eval_gen.py``
               score it.  **This is the number to quote.**
    ``*_rt``   ``decode(encode(label))``, the round-tripped reference this function
               used to use exclusively.  The round trip is lossy on 23% of labels,
               and the model emits token sequences, so it often matches this one
               exactly; that inflated every historical Ext J number by ~13 points.

    ``topk`` is the number that matters for the structured loss: it says whether
    a correct IDS exists anywhere in the beam at all.  If it is zero the margin
    loss has no positive to raise and silently degrades to cross entropy, so this
    is the quantity that decides when stage 2 can take over.

    Sequence cross entropy is *not* reported: training targets the shortest
    equivalent IDS while the stored label is the canonical long form, so a CE
    number would compare two different strings and means nothing.
    """
    model.eval()
    counts = dict.fromkeys(
        ("strict", "equiv", "topk", "strict_rt", "equiv_rt", "topk_rt", "tok_exact"), 0
    )
    total = 0
    gram = IdsGrammar(tokenizer._id_to_token, tokenizer.eos_id)
    i = 0
    enc_spread = 0.0
    enc_batches = 0
    for batch in loader:
        images = batch["image"].to(device)
        tokens = batch["tokens"]
        # ``GlyphDS`` returns the label it encoded in ``ids``; that is the stored
        # string this split was built from, i.e. the raw reference.  Older
        # callers that hand-build batches may omit it.
        stored = batch.get("ids")
        memory = encode(model, images, mem_pool)
        # If the encoder output stops varying across the batch, the decoder can
        # only learn the label marginal: the loss keeps falling while accuracy
        # stays at zero.  Worth reporting every time, because that failure looks
        # exactly like ordinary underfitting from the loss curve alone.
        if memory.shape[0] > 1:
            enc_spread += float(memory.mean(dim=1).std(dim=0).mean())
            enc_batches += 1
        seqs = constrained_beam(
            model,
            images,
            tokenizer._id_to_token,
            tokenizer.bos_id,
            tokenizer.eos_id,
            beam=max(beam, 1),
            max_len=max_len,
            len_alpha=len_alpha,
            grammar=gram,
            return_n=beam,
            memory=memory,
        )
        for local, cands in enumerate(seqs):
            if cands and isinstance(cands[0], int):
                cands = [cands]  # return_n == 1 returns a flat list
            if golds is not None and i < len(golds):
                gold = golds[i]
            elif stored is not None:
                gold = stored[local]
            else:
                gold = tokenizer.decode(tokens[local].tolist(), strip_special=True)
            i += 1
            total += 1
            texts = [tokenizer.decode(c, strip_special=True) for c in cands]
            pred = texts[0]
            gold_rt = tokenizer.decode(
                tokenizer.encode(gold, max_len=max_len), strip_special=True
            )
            if pred == gold:
                counts["strict"] += 1
                counts["equiv"] += 1
            elif same_glyph(pred, gold):
                counts["equiv"] += 1
            if pred == gold_rt:
                counts["strict_rt"] += 1
                counts["equiv_rt"] += 1
            elif same_glyph(pred, gold_rt):
                counts["equiv_rt"] += 1
            # Token-level exactness avoids the tokenizer round-trip ceiling: the
            # string metric saturates at 0.7675 because tokenize resolves
            # characters to stroke primitives and decode cannot undo that, so a
            # perfect model still scores 0.7675 on strings.  Without this number a
            # genuinely improving model looks stuck.  Measured against the raw
            # label, which is the sequence the model is asked to produce.
            gold_ids = tokenizer.encode(gold, max_len=max_len)
            if tokenizer.eos_id in gold_ids:
                gold_ids = gold_ids[: gold_ids.index(tokenizer.eos_id) + 1]
            if list(cands[0])[: len(gold_ids)] == gold_ids:
                counts["tok_exact"] += 1
            if any(t == gold or same_glyph(t, gold) for t in texts if t):
                counts["topk"] += 1
            if any(t == gold_rt or same_glyph(t, gold_rt) for t in texts if t):
                counts["topk_rt"] += 1
        if limit and total >= limit:
            break
    n = max(1, total)
    out = {k: v / n for k, v in counts.items()}
    out.update({"n": total, "beam": beam, "enc_spread": enc_spread / max(1, enc_batches)})
    return out


class CandidateCache:
    """Model-generated IDS candidates, decoded in bulk and reused across steps.

    Decoding is the expensive half of the structured loss and the candidates it
    produces are a slowly-varying function of the weights, so they are decoded
    once per refresh and then only *scored* every step.
    """

    def __init__(self, path: Path | None, diverse: bool = False):
        self.path = path
        self.diverse = diverse
        self.map: dict[str, list[str]] = {}
        self.loaded = False

    def load(self) -> bool:
        if self.path is None or not self.path.exists():
            return False
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                self.map[rec["file"]] = rec.get("cands", [])
        self.loaded = True
        return True

    def get(self, files: list[str]) -> list[list[str]] | None:
        """Candidates for every file, or ``None`` if any row is missing.

        Partial hits are not usable: the loss needs a fixed K for every row in the
        batch, and substituting anything for a missing candidate would invent
        supervision.
        """
        if not self.loaded:
            return None
        out = [self.map.get(f, []) for f in files]
        if any(not row for row in out):
            return None
        return out

    @torch.no_grad()
    def refresh(
        self,
        model,
        rows: list[dict],
        root: Path,
        tok,
        device,
        cand_k: int,
        size: int,
        max_len: int,
        batch_size: int = 32,
        diverse: bool = False,
        mem_pool: int = 0,
    ) -> dict:
        """Re-decode *rows* and rewrite the cache; returns top-K hit statistics."""
        from PIL import Image

        from tools.grammar_decode import constrained_beam

        if self.path is None:
            return {"topk": 0.0, "n": 0}
        tf = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        )
        gram = IdsGrammar(tok._id_to_token, tok.eos_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        hit = total = 0
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fout:
            for start in range(0, len(rows), batch_size):
                chunk = rows[start : start + batch_size]
                # `root` may be several image roots (codechart + fonts + a synthetic
                # corpus); resolve each row against the first one that has it, which is
                # the same rule the dataset loader uses.
                def _open(e):
                    for base in (root if isinstance(root, (list, tuple)) else [root]):
                        p = Path(base) / e["file"]
                        if p.exists():
                            return Image.open(p).convert("L")
                    raise FileNotFoundError(e["file"])

                images = torch.stack([tf(_open(e)) for e in chunk]).to(device)
                cands = constrained_beam(
                    model,
                    images,
                    tok._id_to_token,
                    tok.bos_id,
                    tok.eos_id,
                    beam=cand_k,
                    max_len=max_len,
                    grammar=gram,
                    return_n=cand_k,
                    memory=encode(model, images, mem_pool),
                    diverse=diverse,
                )
                for entry, row in zip(cands, chunk):
                    texts = [tok.decode(c, strip_special=True) for c in entry]
                    texts = [t for t in texts if t][:cand_k] or [row["ids"]]
                    total += 1
                    if any(t == row["ids"] or same_glyph(t, row["ids"]) for t in texts):
                        hit += 1
                    self.map[row["file"]] = texts
                    fout.write(
                        json.dumps(
                            {"file": row["file"], "gold": row["ids"], "cands": texts},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        tmp.replace(self.path)
        self.loaded = True
        return {"topk": hit / max(1, total), "n": total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_codecharts")
    ap.add_argument("--labels", default="labels_c150.jsonl")
    ap.add_argument("--holdout-labels", default="labels_extj.jsonl")
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=96)
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--enc-depth", type=int, default=None,
                    help="encoder blocks PER STAGE. Omit to keep the historical pyramid (2,2,6,2); "
                         "this argument used to be accepted and ignored")
    ap.add_argument("--enc-depths", default=None,
                    help="comma-separated block counts, one per stage, e.g. '6' or '2,2,2'")
    ap.add_argument("--enc-width", type=int, default=128,
                    help="Swin base width. With --enc-stages 1 there are no patch merges, so this "
                         "IS the width of every memory token; the hard-coded 128 was too narrow "
                         "once the pyramid that used to widen to 512/1024 was removed")
    ap.add_argument("--enc-window", type=int, default=8,
                    help="Swin attention window, in patches. The receptive field relative to the "
                         "glyph is enc_window*patch_size/image_size, so the default 8 covers half "
                         "the image at 64 px but a quarter of it at 128 px; scale it with the image "
                         "size to keep the two regimes comparable (attention cost is quadratic in "
                         "this number)")
    ap.add_argument("--mem-pool", type=int, default=1,
                    help="average-pool the encoder memory k x k before the decoder. The decoder "
                         "cross-attends to every memory token at every step, so this is the "
                         "dominant cost: one step takes 23.65 ms at 2304 tokens and 6.60 ms at "
                         "576 (measured). Applied to a model trained without it, pooling by 2 "
                         "costs 0.33 points of vs_char, so it belongs here rather than in the "
                         "evaluator")
    ap.add_argument("--enc-vit-model", default="",
                    help="timm model name for --enc-vit (default the ImageNet-21k ViT-S/16); a "
                         "larger backbone is the one capacity lever that was never tested after "
                         "the vocabulary fix changed what the model has to learn")
    ap.add_argument("--enc-vit", action="store_true",
                    help="use a pretrained ImageNet-21k ViT-S/16 encoder (25 M params, 196 memory tokens) "
                         "instead of the from-scratch Swin; --image-size must be 224 and --patch-size 16")
    ap.add_argument("--enc-pos", action="store_true",
                    help="add an absolute 2-D positional vector to each memory token. Without it "
                         "the encoder output is position-invariant AS A MULTISET: the decoder's "
                         "cross-attention is a set function and the encoder has no absolute "
                         "position, so ink at patch (2,2) and ink at patch (24,24) were measured "
                         "to produce bit-identical memory and the same IDS")
    ap.add_argument("--patch-size", type=int, default=4,
                    help="encoder patch size; 4 at 64 px gives a 16x16 initial grid")
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation steps; effective batch is batch_size*accum. Needed "
                         "for large image sizes, where a useful batch does not fit in memory")
    ap.add_argument("--enc-stages", type=int, default=0,
                    help="number of Swin stages. 0 keeps all four. Fewer stages means a coarser "
                         "feature pyramid but MORE spatial tokens to cross-attend to: at 64 px, "
                         "4 stages give 4 tokens (2x2), 3 give 16 (4x4), 2 give 64 (8x8). Four "
                         "vectors is very little for a glyph made of seven parts")
    ap.add_argument("--dec-depth", type=int, default=4)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1e-4,
                    help="AdamW weight decay (use 0 for in-domain fitting/memorisation runs)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--eval-samples", type=int, default=400)
    ap.add_argument("--beam", type=int, default=5, help="Beam width used for the Ext J metric")
    ap.add_argument("--eval-every", type=int, default=1, help="Epochs between Ext J evaluations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", choices=["off", "bf16", "fp16"], default="bf16",
                    help="mixed-precision training. Nothing else in this project has ever run "
                         "outside fp32, which leaves the tensor cores idle; bf16 keeps fp32's "
                         "exponent range so no loss scaling is needed. Evaluation stays fp32 so "
                         "metrics remain comparable with every number in the report")
    ap.add_argument("--tf32", action="store_true",
                    help="allow TF32 for fp32 matmuls (on by default whenever --amp is active)")
    ap.add_argument("--save-dir", default="checkpoints")
    ap.add_argument("--run-name", default="gen_extj")
    ap.add_argument("--loss", choices=["ce", "marginal", "margin"], default="ce",
                    help="ce = plain cross entropy (warm start); margin = equivalence-aware "
                         "structured loss over the model's own K-best candidates")
    ap.add_argument("--cand-k", type=int, default=4, help="candidates per image for --loss margin")
    ap.add_argument("--margin", type=float, default=0.5, help="hinge margin for --loss margin")
    ap.add_argument("--cand-cache", default="",
                    help="dir for cached candidates; decoded once per refresh and reused. Without "
                         "it every margin step pays for a full beam search")
    ap.add_argument("--cand-refresh", type=int, default=1,
                    help="refresh cached candidates every N epochs (0 = never, after the first build)")
    ap.add_argument("--cand-refresh-rows", type=int, default=4000,
                    help="how many training rows the candidate cache covers; the margin loss falls "
                         "back to on-the-fly decoding for rows not in the cache")
    ap.add_argument("--cand-diverse", action="store_true",
                    help="pick K candidates with distinct canonical spellings instead of top-K "
                         "near-duplicates")
    ap.add_argument("--canon-labels", action="store_true",
                    help="train on the re-bracketing normal form of each label")
    ap.add_argument("--style-balance", action="store_true",
                    help="sample training rows so the glyph-style mix moves toward the holdout's "
                         "(Ext J is 43%% V/B against 6.6%% in training)")
    ap.add_argument("--style-lo", type=float, default=0.3,                    help="floor on a style's sampling weight (keeps styles absent from the "
                         "holdout in the mix)")
    ap.add_argument("--style-hi", type=float, default=4.0,
                    help="cap on a style's sampling weight (guard against over-fitting a "
                         "narrow subset)")
    ap.add_argument("--bbox-mode", choices=["embed", "bias"], default="embed",
                    help="embed: add the box to the token embedding; bias: penalise "
                         "memory tokens outside the box inside cross-attention")
    ap.add_argument("--bbox", action="store_true",
                    help="give the decoder the box the token being written occupies, derived from "
                         "the IDS prefix (model/ids_geom.py). The branch is zero-initialised, so "
                         "warm-starting an existing checkpoint is bit-exact and the geometry is "
                         "learned from no effect")
    ap.add_argument("--stroke-jitter", type=float, default=0.0,
                    help="probability of a one-pixel stroke-weight change per sample. The "
                         "measured gap is image variation, not character novelty (fit 0.9950 "
                         "vs in-domain 0.9400 vs Ext J 0.9250 at 192 px), and stroke weight is "
                         "what separates the style families most visibly")
    ap.add_argument("--scale-lo", type=float, default=0.92,
                    help="lower bound of RandomAffine scale augmentation")
    ap.add_argument("--scale-hi", type=float, default=1.08,
                    help="upper bound of RandomAffine scale augmentation")
    ap.add_argument("--enc-pplcnet", action="store_true",
                    help="use the PPLCNetV4 (PaddleOCR rec_lcnetv4) encoder at 128px")
    ap.add_argument("--pplcnet-init", default="",
                    help="with --enc-pplcnet: load the backbone/proj/pos/norm weights "
                         "from a GlyphStudio IDS checkpoint (no WS2024 data)")
    ap.add_argument("--gs-normalize", action="store_true",
                    help="use GlyphStudio's crop-to-ink + 6%% pad normalization (needed for --enc-pplcnet)")
    ap.add_argument("--book-aug", action="store_true",
                    help="woodblock/scan degradations (ink bleed, erosion, low-res, noise, JPEG)")
    ap.add_argument("--blur-hi", type=float, default=1.2,
                    help="upper sigma of the training Gaussian blur (raise for blurry inputs)")
    ap.add_argument("--no-aug", action="store_true",
                    help="disable all training-time image augmentation (use the eval resize path); "
                         "for in-domain fitting when the evaluation images themselves are trained on")
    ap.add_argument("--embed-scale", type=float, default=1.0,
                    help="multiply token embeddings by this before the decoder "
                         "(GS uses sqrt(dim)=16; our from-scratch models use 1)")
    ap.add_argument("--crop-aug", type=float, default=0.0,
                    help="probability that a training row also contributes a component-crop row, "
                         "supervised by that component's own IDS. Targets the measured error class: "
                         "38.6% of misses have the right operator sequence and wrong leaves, and at "
                         "192 px a component of a three-part glyph has 2-4 px strokes")
    ap.add_argument("--mix-labels", default="",
                    help="comma-separated extra label files appended to the training set. Their "
                         "``file`` paths are resolved under --extra-images, which is how the "
                         "style-diversity renders (tools/gen_font_glyphs.py) are mixed in without "
                         "copying 600k images next to the codecharts")
    ap.add_argument("--allow-extj-mix", action="store_true",
                    help="DO NOT USE for the zero-shot headline: lets mix rows name Ext J "
                         "characters, which prices the exposure advantage (what a model that "
                         "has seen the holdout characters would score) under our own protocol. "
                         "GlyphStudio is an independent system and whether it saw them is "
                         "unknown, so the resulting number is a bound, not a reproduction")
    ap.add_argument("--all-chars", action="store_true",
                    help="train on every character in the labels, Ext J included, and on mix rows "
                         "regardless of their `composed` character. This is for the full-data "
                         "run: it gives up the Ext J zero-shot protocol, so pair it with an "
                         "independent holdout such as WS2024 instead of labels_extj.jsonl")
    ap.add_argument("--mix-rows", type=int, default=0,
                    help="how many rows to keep from --mix-labels (0 = all). Sampling is seeded, so "
                         "two runs that name the same number see the same subset")
    ap.add_argument("--extra-images", default="",
                    help="comma-separated data roots searched after <data-root>/images when opening "
                         "an image; used together with --mix-labels")
    ap.add_argument("--auto-stage2", action="store_true",
                    help="switch from CE to the margin loss automatically once top-K hit rate on the "
                         "training split exceeds --stage2-topk")
    ap.add_argument("--stage2-topk", type=float, default=0.05,
                    help="top-K hit rate that unlocks stage 2; below it the margin loss has no "
                         "positive candidate to raise and silently behaves like CE")
    ap.add_argument("--deadline", default="",
                    help="ISO timestamp; finish the current epoch and stop. Protects an overnight run "
                         "from overrunning its budget")
    ap.add_argument("--stage2-from", type=int, default=0,
                    help="epoch to switch from CE to --loss; 0 = use --loss from the start")
    ap.add_argument("--multi-ref", type=int, default=1,
                    help="--loss marginal only: how many equivalence-class members to sample per glyph")
    ap.add_argument("--multi-ref-cap", type=int, default=8,
                    help="--multi-ref >1 only: |T(x)|, writable descriptions kept per glyph")
    ap.add_argument("--multi-ref-granular", action="store_true",
                    help="--multi-ref >1 only: keep only members that are a *different "
                         "description* (a subtree written as a character) and are no longer "
                         "than the stored label.  Drops the 38%% that differ only in "
                         "bracketing, which --canon-labels has already normalised away and "
                         "the metric cannot see, and the deeper expansions that would cost "
                         "more positions to generate")
    ap.add_argument("--prefix-noise", type=float, default=0.0,
                    help="probability of replacing each decoder input token with a random one. "
                         "Teacher forcing gives the model a perfect prefix, so it never learns to "
                         "recover: measured 0.9883 whole-sequence accuracy given the true prefix "
                         "versus 0.7461 free-running. Corrupting the prefix teaches recovery from "
                         "the model's own mistakes, which is where that 24-point gap lives")
    ap.add_argument("--sched-sample", type=float, default=0.0,
                    help="probability of feeding the model's own previous prediction instead of the "
                         "true token (scheduled sampling). Unlike random corruption this puts the "
                         "decoder in the states it actually visits at inference")
    ap.add_argument("--task", choices=["generate", "correct"], default="generate",
                    help="generate = autoregressive image->IDS; correct = non-causal denoising "
                         "pass that rewrites a whole (partly wrong) IDS given the image. The "
                         "corrector exists because measurement showed 1.0000 whole-sequence "
                         "accuracy with the true prefix but 0.7583 generating freely: the error is "
                         "compounding, and a left-to-right decoder cannot repair it")
    ap.add_argument("--corrupt", type=float, default=0.25,
                    help="--task correct: fraction of tokens replaced in the input")
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-from", default="",
                    help="load weights only and start a fresh run (fresh optimiser, scheduler, "
                         "step and epoch). Use this to warm-start a higher-resolution model: no "
                         "parameter depends on the memory-token grid, so a 256-token checkpoint "
                         "loads straight into a 1024-token model")
    ap.add_argument("--init-partial", action="store_true",
                    help="with --init-from: skip tensors whose *shape* differs instead of "
                         "raising. Only the window-dependent ones differ (WAttn.rp, shift "
                         "masks), so this is what makes an --enc-window comparison cost four "
                         "epochs instead of twenty")
    ap.add_argument("--vocab", default="",
                    help="use this vocabulary file instead of rebuilding it from the training labels. "
                         "Required when resuming with --max-train, because a subset yields a smaller "
                         "vocabulary and the checkpoint would not load")
    ap.add_argument("--len-alpha", type=float, default=0.0,
                    help="length normalisation exponent when choosing between finished IDS")
    ap.add_argument("--skip-eval", action="store_true",
                    help="train and save checkpoints but do not run the beam-search evaluation "
                         "inside the loop. The pre-evaluation checkpoint is still written after "
                         "every epoch, so memory-constrained or shared-GPU runs can evaluate "
                         "separately (tools/ws2024.py or tools/eval_vs.py) when the card is free")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    root = Path(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # Mixed precision.  Nothing here was ever run in anything but fp32, which
    # leaves the tensor cores of any post-Volta card idle: bf16 keeps fp32's
    # exponent range, so it needs no loss scaling and no gradient clipping
    # change, while halving the bytes moved and doubling matmul throughput.
    # `--amp off` reproduces the historical numerics exactly.
    amp_dtype = None
    if args.amp != "off" and device.type == "cuda":
        amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
        if amp_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print("bf16 unsupported on this device; falling back to fp16", flush=True)
            amp_dtype = torch.float16
        # Matmuls below the autocast region (the logits cast, the loss) stay fp32.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if args.tf32 and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"device {device}  amp {args.amp if amp_dtype else 'off'}  tf32 {args.tf32}",
          flush=True)

    def autocast():
        """Context for every forward pass: the model and the decoder both live here."""
        if amp_dtype is None:
            from contextlib import nullcontext

            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=amp_dtype)

    rows = [json.loads(ln) for ln in (root / args.labels).read_text(encoding="utf-8").splitlines() if ln]
    # The whole point is generalisation to Ext J: keep it out of training entirely.
    # ``--all-chars`` drops that hold-out because the full-data run trains on all
    # known characters; it must then be judged on an independent inventory.
    if args.all_chars:
        train_rows = [e for e in rows if e.get("ids") and e.get("composed")]
    else:
        train_rows = [e for e in rows if e.get("ids") and e.get("composed") and not is_extj(e["composed"])]
    random.Random(args.seed).shuffle(train_rows)
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    val_rows = train_rows[int(len(train_rows) * 0.97) :]
    train_rows = train_rows[: int(len(train_rows) * 0.97)]

    # Style-diversity rows.  They are *added* to the codechart corpus rather than
    # replacing it: the codecharts are the only renders that share a source with
    # the holdout, so they stay, and the fonts add shape variation of the same
    # components.  Ext J characters are dropped here for the same reason they are
    # dropped above -- the holdout is 4,298 unseen characters, and a font render
    # of one of them would be exactly the exposure the audit exists to catch.
    mix_rows: list[dict] = []
    if args.mix_labels:
        pool_rows: list[dict] = []
        for spec in args.mix_labels.split(","):
            spec = spec.strip()
            if spec:
                pool_rows += [
                    json.loads(ln) for ln in Path(spec).read_text(encoding="utf-8").splitlines() if ln
                ]
        # A synthetic row has an id but no character it stands for, so `composed`
        # is empty by construction; requiring it silently dropped every generated
        # corpus (measured: 200 k nested rows became 0) while the run still looked
        # healthy.  The Ext J exclusion only applies to rows that name a character,
        # and `--allow-extj-mix` exists only to price the exposure advantage under our
        # own protocol (for a clearly labelled diagnostic); it must never be used for the
        # zero-shot headline. GlyphStudio's training list is not public, so its numbers
        # are not evidence that it trained on these characters.
        pool_rows = [
            e for e in pool_rows
            if e.get("ids") and (args.all_chars or args.allow_extj_mix
                                or not is_extj(e.get("composed") or ""))
        ]
        random.Random(args.seed + 1).shuffle(pool_rows)
        mix_rows = pool_rows[: args.mix_rows] if args.mix_rows else pool_rows
        print(
            f"mix: {len(mix_rows)} rows from {args.mix_labels} (pool {len(pool_rows)}, "
            f"{len(mix_rows) / max(len(train_rows), 1):.2%} of the codechart rows)",
            flush=True,
        )

    hold_rows = [
        json.loads(ln)
        for ln in (root / args.holdout_labels).read_text(encoding="utf-8").splitlines()
        if ln
    ]
    # Evaluate a random slice, not the head.  ``labels_extj.jsonl`` is in code
    # point order and its first 200 entries are 6-10 points harder than the full
    # set -- in either direction, so it is bias, not noise.  Every historical
    # Ext J number in the training log came from that biased head.
    random.Random(args.seed).shuffle(hold_rows)
    if args.canon_labels:
        # Training on the normal form removes the obligation to guess which
        # bracketing we happened to store.  Evaluation keeps the original labels
        # and scores with the equivalence test, so nothing is made easier there.
        changed = 0
        for e in train_rows:
            c = canonical_form(e["ids"])
            if c != e["ids"]:
                e["ids"] = c
                changed += 1
        for e in val_rows:
            e["ids"] = canonical_form(e["ids"])
        for e in mix_rows:
            e["ids"] = canonical_form(e["ids"])
        print(f"canonical labels: rewrote {changed}/{len(train_rows)} training labels", flush=True)
    # The fonts are added *after* --max-train has taken its slice of the codechart
    # corpus, so the two corpora are specified independently: the size of the
    # style set cannot silently shrink the in-domain set.
    n_codechart = len(train_rows)
    train_rows = train_rows + mix_rows
    print(f"train {len(train_rows)} ({n_codechart} codechart + {len(mix_rows)} style)  "
          f"val {len(val_rows)}  extj {len(hold_rows)}")

    # Every image root, in resolution order: the codechart corpus first, then
    # whatever --extra-images names.  Paths in ``--mix-labels`` are relative to
    # their own root, so a font row and a chart row stay distinguishable.
    img_dirs = [root / "images"]
    for spec in args.extra_images.split(","):
        spec = spec.strip()
        if spec:
            img_dirs.append(Path(spec))
    if len(img_dirs) > 1:
        print(f"image roots: {[str(p) for p in img_dirs]}", flush=True)

    tok = IDSTokenizer.from_labels(e["ids"] for e in train_rows)
    vocab_path = Path(args.save_dir) / f"{args.run_name}_vocab.txt"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    if args.vocab:
        tok = IDSTokenizer.load_vocab(args.vocab)
        print(f"vocab {tok.vocab_size} <- {args.vocab} (explicit)")
    elif args.resume and vocab_path.exists():
        tok = IDSTokenizer.load_vocab(vocab_path)
        print(f"vocab {tok.vocab_size} <- {vocab_path} (resume)")
    else:
        tok.save_vocab(vocab_path)
        print(f"vocab {tok.vocab_size} -> {vocab_path}")

    # Component-crop rows are appended *before* the target pool is built, so a crop
    # is supervised through the same equivalence machinery as a whole glyph.  The
    # evaluation datasets keep the unexpanded rows: they must score whole glyphs.
    train_fit_rows = expand_crop_rows(train_rows, tok, args.max_seq_len, args.crop_aug)
    train_ds = GlyphDS(train_fit_rows, img_dirs, tok, args.image_size, args.max_seq_len,
                       not args.no_aug,
                       stroke_jitter=args.stroke_jitter, with_bbox=args.bbox,
                       scale_lo=args.scale_lo, scale_hi=args.scale_hi,
                       gs_normalize=args.gs_normalize, blur_hi=args.blur_hi,
                       book_aug=args.book_aug)
    va_ds = GlyphDS(
        val_rows[: args.eval_samples], img_dirs, tok, args.image_size, args.max_seq_len, False
    )
    tr_ds = GlyphDS(
        train_rows[: args.eval_samples], img_dirs, tok, args.image_size, args.max_seq_len, False
    )
    ho_ds = GlyphDS(hold_rows[: args.eval_samples], img_dirs, tok, args.image_size, args.max_seq_len, False)

    if args.multi_ref > 1:
        pool = TargetPool(
            train_fit_rows,
            tok,
            args.multi_ref_cap,
            args.max_seq_len,
            tok.pad_id,
            Path(args.save_dir) / "target_pool_cache.json",
            granular_only=args.multi_ref_granular,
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

    collate = TrimCollate(tok.pad_id)
    sampler = None
    if args.style_balance:
        weights = style_weights(train_rows, hold_rows, args.style_lo, args.style_hi)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
        cur, tgt = style_shares(train_rows), style_shares(hold_rows)
        per_style = {
            style_tag(r["file"]): w for r, w in zip(train_rows, weights)
        }
        got = weighted_shares(cur, per_style)
        print("style mix  train -> sampler -> extj:", flush=True)
        for st in sorted(cur, key=lambda k: -cur[k]):
            print(f"  {st:3s} {cur[st]:6.3f} -> {got[st]:6.3f}   (extj {tgt.get(st, 0.0):6.3f})",
                  flush=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler,
                              num_workers=args.workers, drop_last=True, pin_memory=True,
                              persistent_workers=args.workers > 0, collate_fn=collate)
    # Once the margin loss is active its candidates come from the cache, which
    # only covers a prefix of the training rows.  Without this the other ~98% of
    # batches would miss the cache and fall back to decoding every step, which is
    # 4.4x the cost of a CE step and would stall the run.
    stage2_loader = None
    if args.cand_cache and args.cand_refresh_rows:
        rows_s2 = train_rows[: args.cand_refresh_rows]
        if len(rows_s2) >= args.batch_size:
            ds_s2 = GlyphDS(rows_s2, img_dirs, tok, args.image_size, args.max_seq_len, True)
            stage2_loader = DataLoader(
                ds_s2, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                drop_last=True, pin_memory=True, persistent_workers=args.workers > 0,
                collate_fn=collate,
            )
            print(
                f"stage-2 subset: {len(rows_s2)} rows, {len(stage2_loader)} batches per pass",
                flush=True,
            )
    va_loader = DataLoader(va_ds, batch_size=max(8, args.batch_size // 2), shuffle=False,
                           num_workers=2, collate_fn=collate)
    tr_loader = DataLoader(tr_ds, batch_size=max(8, args.batch_size // 2), shuffle=False,
                           num_workers=2, collate_fn=collate)
    ho_loader = DataLoader(ho_ds, batch_size=max(8, args.batch_size // 2), shuffle=False,
                           num_workers=2, collate_fn=collate)

    enc_depths = None
    if args.enc_depths:
        enc_depths = tuple(int(x) for x in str(args.enc_depths).split(",") if x.strip())
    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        img_size=args.image_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        enc_width=args.enc_width,
        enc_depth=args.enc_depth,
        enc_depths=enc_depths,
        enc_stages=args.enc_stages or None,
        dec_depth=args.dec_depth,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
        enc_window=args.enc_window,
        enc_pos=args.enc_pos,
        enc_vit=args.enc_vit,
        enc_vit_name=args.enc_vit_model,
        enc_pplcnet=args.enc_pplcnet,
        embed_scale=args.embed_scale,
    ).to(device)
    model.uses_bbox = bool(args.bbox)
    model.decoder.bbox_mode = args.bbox_mode
    if args.enc_pplcnet and args.pplcnet_init:
        gs = torch.load(args.pplcnet_init, map_location="cpu", weights_only=False)
        sd = gs["model"]
        enc_sd = {k: v for k, v in sd.items()
                  if k.split(".")[0] in ("backbone", "proj", "row_pos", "col_pos", "visual_norm")}
        missing, unexpected = model.encoder.load_state_dict(enc_sd, strict=False)
        print(f"pplcnet init: loaded {len(enc_sd)} tensors; missing {len(missing)} "
              f"unexpected {len(unexpected)}", flush=True)
    # Record the resolved architecture so a checkpoint always rebuilds as itself.
    args.enc_depths = list(model.enc_depths)
    _grid = model.encoder.out_grid
    _pooled = (f" (pooled {_grid[0] // args.mem_pool}x{_grid[1] // args.mem_pool} for the decoder)"
               if args.mem_pool >= 2 else "")
    print(f"params {sum(p.numel() for p in model.parameters()):,}  enc_depths {model.enc_depths}"
          f"  enc_window {args.enc_window}  enc_pos {args.enc_pos}"
          f"  memory {_grid[0]}x{_grid[1]}{_pooled}")

    if args.init_from:
        if args.resume:
            raise SystemExit("--init-from and --resume are exclusive: --resume already restores weights")
        n = load_weights_into(model, args.init_from, device,
                              allow_shape_mismatch=args.init_partial)
        print(f"initialised {n} tensors from {args.init_from}; optimiser/scheduler/epoch are fresh",
              flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    def lr_at(step: int) -> float:
        warm = 500
        if step < warm:
            return step / max(1, warm)
        # Clamp: resuming from a checkpoint whose step count exceeds this run's
        # budget would otherwise push p past 1, and cos(pi*p) turns the multiplier
        # negative -- i.e. gradient ascent.
        p = min(1.0, (step - warm) / max(1, total_steps - warm))
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step = 0
    start_epoch = 1
    best_equiv = 0.0
    stage2_on = False
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        load_generator_state(model, ck["model_state_dict"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        if "scheduler" in ck:
            sched.load_state_dict(ck["scheduler"])
        step = int(ck.get("step", 0))
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_equiv = float(ck.get("best_equiv", ck.get("extj_acc", 0.0)))
        print(
            f"resumed {args.resume}: epoch {start_epoch - 1} done, step {step}, "
            f"best extj {best_equiv:.4f}",
            flush=True,
        )

    cand_cache = CandidateCache(
        Path(args.cand_cache) / f"{args.run_name}_k{args.cand_k}.jsonl" if args.cand_cache else None,
        diverse=args.cand_diverse,
    )
    if cand_cache.path is not None:
        if cand_cache.load():
            print(f"candidate cache loaded: {len(cand_cache.map)} entries", flush=True)
        else:
            print("candidate cache empty; will be built at the first margin epoch", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        if args.deadline:
            left = (datetime.fromisoformat(args.deadline) - datetime.now()).total_seconds()
            if left < 0:
                print(f"deadline {args.deadline} reached; stopping before epoch {epoch}", flush=True)
                break
        model.train()
        t0 = time.time()
        run = 0.0
        nb = 0
        run_acc = 0.0
        run_nopos = 0
        run_samp = 0
        use_margin = (
            args.loss == "margin" or stage2_on
        ) and (args.stage2_from == 0 or epoch >= args.stage2_from)
        active_loader = stage2_loader if (use_margin and stage2_loader is not None) else train_loader
        if use_margin and cand_cache.path is not None:
            stale = (
                not cand_cache.loaded
                or not cand_cache.map
                or (args.cand_refresh > 0 and (epoch - args.stage2_from) % args.cand_refresh == 0)
            )
            if stale:
                # Refresh with the current weights, in eval mode, before the epoch.
                was = model.training
                model.eval()
                t_r = time.time()
                st = cand_cache.refresh(
                    model,
                    train_rows[: args.cand_refresh_rows],
                    img_dirs,
                    tok,
                    device,
                    args.cand_k,
                    args.image_size,
                    args.max_seq_len,
                    diverse=cand_cache.diverse,
                    mem_pool=args.mem_pool,
                )
                if was:
                    model.train()
                print(
                    f"  refreshed candidates for {st['n']} samples: "
                    f"correct IDS in top-{args.cand_k} {st['topk']:.4f} ({time.time()-t_r:.0f}s)",
                    flush=True,
                )

        for batch in active_loader:
            images = batch["image"].to(device, non_blocking=True)
            tokens = batch["tokens"].to(device, non_blocking=True)
            if args.bbox and "bbox" in batch:
                batch["bbox"] = batch["bbox"].to(device, non_blocking=True)
            if (nb % args.accum) == 0:
                opt.zero_grad(set_to_none=True)
            if use_margin:
                with autocast():
                    loss, st = _structured_step(
                        model, images, batch["ids"], tok, device,
                        cand_k=args.cand_k, margin=args.margin,
                        cached=cand_cache.get(batch["file"]),
                        diverse=args.cand_diverse,
                        mem_pool=args.mem_pool,
                    )
                run_acc += st["accept_rate"]
                run_nopos += st["no_positive"]
                run_samp += images.shape[0]
            elif args.task == "correct":
                # Non-causal denoising: feed a corrupted copy of the target and ask
                # for the clean one, with the image as the anchor.  Every position
                # sees the whole corrupted sequence, so the model can use the
                # surrounding context to repair a wrong token -- which is precisely
                # what the autoregressive decoder cannot do.
                inp = tokens.clone()
                hit = torch.rand(inp.shape, device=device) < args.corrupt
                hit[:, 0] = False
                hit |= tokens == tok.pad_id
                draw = torch.randint(4, tok.vocab_size, inp.shape, device=device)
                inp = torch.where(hit, draw, inp)
                with autocast():
                    logits = model(images, inp, causal=False)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), tokens.reshape(-1),
                    ignore_index=tok.pad_id,
                )
            elif pool is None:
                inp, tgt = tokens[:, :-1], tokens[:, 1:]
                if args.prefix_noise > 0:
                    # Corrupt the decoder's *input* only; the targets stay the true
                    # next tokens, so the model must produce the right continuation
                    # from a wrong prefix -- the situation it always faces at
                    # inference and never sees under teacher forcing.
                    noisy = torch.rand(inp.shape, device=device) < args.prefix_noise
                    noisy[:, 0] = False  # never corrupt BOS
                    draw = torch.randint(4, tok.vocab_size, inp.shape, device=device)
                    inp = torch.where(noisy, draw, inp)
                if args.sched_sample > 0:
                    # Scheduled sampling: substitute the model's *own* argmax for the
                    # true previous token.  Random replacement was measured to hurt
                    # (teacher-forced 1.000 -> 0.908, free-running 0.758 -> 0.692)
                    # because it creates states that never occur at inference, so the
                    # model learns to hedge instead of to recover.  Its own mistakes
                    # are exactly the states it does visit.
                    with torch.no_grad():
                        with autocast():
                            own = model(images, inp).argmax(dim=-1)
                    take = torch.rand(inp.shape, device=device) < args.sched_sample
                    take[:, 0] = False
                    inp = torch.where(take, own, inp)
                with autocast():
                    logits = model(images, inp,
                                   bbox=batch.get("bbox") if args.bbox else None)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=tok.pad_id
                )
            else:
                with autocast():
                    loss = _marginal_step(model, pool, batch, images, tok, args.multi_ref, device,
                                            mem_pool=args.mem_pool)
            # Gradient accumulation: scale by 1/accum so the accumulated gradient
            # equals the mean over the effective batch, then step only every
            # `accum` micro-batches.  This is what makes a large image size usable
            # when the corresponding batch does not fit in memory.
            (loss / args.accum).backward()
            if (nb + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            run += loss.item()
            nb += 1
            if nb % 100 == 0:
                print(f"  e{epoch} {nb}/{len(active_loader)} loss {run/nb:.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)", flush=True)
        print(f"epoch {epoch}: train loss {run/max(1,nb):.4f} ({time.time()-t0:.0f}s)", flush=True)
        # Save before evaluating, not after.  A run of this size died twice at the
        # transition into evaluation (no traceback, no OOM message), and the
        # post-eval save meant the whole epoch was lost both times.  Weights that
        # exist are worth more than a tidier save order.
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "vocab_size": tok.vocab_size,
                "args": vars(args),
                "epoch": epoch,
                "step": step,
                "best_equiv": best_equiv,
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
            },
            Path(args.save_dir) / f"{args.run_name}_last.pt",
        )
        if use_margin:
            print(
                f"  candidate accept rate {run_acc/max(1,nb):.4f}, "
                f"samples with no correct candidate {run_nopos}/{max(1,run_samp)}",
                flush=True,
            )

        if (epoch % args.eval_every == 0 or epoch == args.epochs) and not args.skip_eval:
            model.eval()
            # Seen images first: until this moves off zero the model has not even
            # fit the training set, so Ext J cannot mean anything yet.
            t = eval_split(
                model, tr_loader, tok, device, args.beam, args.max_seq_len,
                  len_alpha=args.len_alpha, mem_pool=args.mem_pool,
            )
            v = eval_split(
                model, va_loader, tok, device, args.beam, args.max_seq_len,
                  len_alpha=args.len_alpha, mem_pool=args.mem_pool,
            )
            h = eval_split(
                model, ho_loader, tok, device, args.beam, args.max_seq_len,
                  len_alpha=args.len_alpha, mem_pool=args.mem_pool,
            )
            print(
                f"  fit(train imgs) {t['equiv']:.4f} [strict {t['strict']:.4f}] n={t['n']}"
                f" | in-domain {v['equiv']:.4f} [strict {v['strict']:.4f}] n={v['n']}"
                f" | EXT J {h['equiv']:.4f} [strict {h['strict']:.4f}] n={h['n']}",
                flush=True,
            )
            # The round-tripped reference is what every historical number used.
            # Printing it next to the stored-label one keeps the two from being
            # compared by accident; only ``*raw`` is comparable to eval_all.
            print(
                f"  same, round-tripped reference (historical, DO NOT quote): "
                f"fit {t['equiv_rt']:.4f} | in-domain {v['equiv_rt']:.4f} | "
                f"EXT J {h['equiv_rt']:.4f}",
                flush=True,
            )
            print(
                f"  token-exact (string metric caps at ~0.767): "
                f"fit {t['tok_exact']:.4f} | in-domain {v['tok_exact']:.4f} | "
                f"EXT J {h['tok_exact']:.4f}",
                flush=True,
            )
            print(
                f"  correct IDS anywhere in beam-{args.beam}: "
                f"fit {t['topk']:.4f} | in-domain {v['topk']:.4f} | EXT J {h['topk']:.4f}",
                flush=True,
            )
            tf_seq, tf_tok = _teacher_forced_seq_acc(model, va_loader, tok, device, limit=args.eval_samples)
            # ``tf_seq`` is measured against the encoded targets, i.e. the
            # round-tripped reference, so the gap must be taken against
            # ``equiv_rt``.  Subtracting the raw accuracy instead is exactly the
            # cross-convention error that produced a "negative compounding gap".
            print(
                f"  teacher-forced (same in-domain images): whole-seq {tf_seq:.4f}, "
                f"token {tf_tok:.4f} | free-running (rt reference) {v['equiv_rt']:.4f} "
                f"-> compounding gap {tf_seq - v['equiv_rt']:+.4f}",
                flush=True,
            )
            if t["enc_spread"] < 1e-4:
                print(
                    "  WARNING: encoder output is constant across images "
                    f"(spread {t['enc_spread']:.2e}). The model is image-blind; "
                    "the loss can keep falling while accuracy stays at zero.",
                    flush=True,
                )
            else:
                print(f"  encoder spread (higher = more image-dependent): {t['enc_spread']:.4f}", flush=True)
            # Best-model gating uses the raw (stored-label) convention, the same
            # one tools/eval_all.py reports.  Checkpoints written before
            # 2026-10-27 recorded the round-tripped figure here instead.
            acc = h["equiv"]
            if args.auto_stage2 and args.loss == "ce" and not stage2_on:
                # Gate on the *training* split: that is where a correct candidate
                # must first exist.  Waiting for it on Ext J would never trigger.
                if t["topk"] >= args.stage2_topk:
                    stage2_on = True
                    print(
                        f"  switching to the margin loss from epoch {epoch + 1}: "
                        f"top-{args.beam} hit rate on training images reached "
                        f"{t['topk']:.4f} (>= {args.stage2_topk})",
                        flush=True,
                    )
                else:
                    print(
                        f"  stage 2 still locked: top-{args.beam} hit rate {t['topk']:.4f} "
                        f"< {args.stage2_topk}",
                        flush=True,
                    )
            if acc > best_equiv:
                best_equiv = acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_size": tok.vocab_size,
                    "args": vars(args),
                    "extj_acc": acc,
                    "extj_acc_rt": h["equiv_rt"],
                    "epoch": epoch,
                    "step": step,
                    "best_equiv": best_equiv,
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                },
                Path(args.save_dir) / f"{args.run_name}_last.pt",
            )
            if best_equiv == acc and acc > 0:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "vocab_size": tok.vocab_size,
                        "args": vars(args),
                        "extj_acc": acc,
                    "extj_acc_rt": h["equiv_rt"],
                        "epoch": epoch,
                        "step": step,
                        "best_equiv": best_equiv,
                    },
                    Path(args.save_dir) / f"{args.run_name}_best.pt",
                )
                print(f"  new best Ext J equiv {acc:.4f} -> {args.run_name}_best.pt", flush=True)

    print("done")


if __name__ == "__main__":
    main()
