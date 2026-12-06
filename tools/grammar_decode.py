"""Grammar-constrained beam search for IDS generation.

An IDS string is not free text.  It is a tree in prefix notation:

    node := IDC node node | IDC node node node | leaf

so the set of *valid next tokens* is fully determined by the prefix.  An
unconstrained decoder happily emits ``⿱一⿱二⿱二`` and then runs off into an
endless repetition of ``一``/``#(S)``, because nothing forbids it and ``<EOS>``
never becomes probable -- a decoder defect, not a recognition one.

``constrained_beam`` masks every step to legal tokens and makes ``<EOS>``
reachable only when the tree is complete.  It looks at no candidate character
list, so decoding stays purely generative: the model still writes the IDS.

Two different things wear brackets, and the tokenizer tells them apart:

* A traversal modifier such as ``[1:]``, ``[.,]`` or ``[l,b]`` stays one token,
  so it lands in ``is_param`` and is treated as opaque: it may appear anywhere
  and is never counted as a node.
* A stroke chain such as ``#(丨b一-丨)`` is split into ``['[', '#(S)', '#(H)',
  '-', '#(S)', ']']``.  That group *is* a leaf (the renderer draws its strokes),
  so closing it consumes one parent slot exactly like any other leaf.
"""

from __future__ import annotations

import copy

import torch

from model.ids_geom import ROOT, SlotWalker

try:  # the parser owns the operator set; hard-coding it here caused a bug
    from idsparser.parser import IDC_ARITY as _PARSER_ARITY

    IDC_ARITY: dict[str, int] = dict(_PARSER_ARITY)
except Exception:  # noqa: BLE001 - grammar must still import without the parser
    IDC_ARITY = {
        "⿰": 2, "⿱": 2, "⿲": 3, "⿳": 3,
        "⿴": 2, "⿵": 2, "⿶": 2, "⿷": 2,
        "⿸": 2, "⿹": 2, "⿺": 2, "⿻": 2,
        "⿼": 2, "⿽": 2, "⿾": 1, "⿿": 1,
    }

SPECIAL = {"<BOS>", "<EOS>", "<PAD>", "<UNK>"}


class IdsGrammar:
    """Pushdown automaton for IDS prefix validity, with a mask cache."""

    def __init__(self, id_to_token: dict[int, str], eos_id: int):
        self.eos_id = eos_id
        n = max(id_to_token) + 1
        self.vocab = n
        self.is_idc = torch.zeros(n, dtype=torch.bool)
        self.arity = torch.zeros(n, dtype=torch.long)
        self.is_leaf = torch.zeros(n, dtype=torch.bool)
        self.is_br_open = torch.zeros(n, dtype=torch.bool)
        self.is_br_close = torch.zeros(n, dtype=torch.bool)
        self.is_param = torch.zeros(n, dtype=torch.bool)
        self.is_special = torch.zeros(n, dtype=torch.bool)

        for tid, tok in id_to_token.items():
            if tok in SPECIAL:
                self.is_special[tid] = True
            elif tok in IDC_ARITY:
                self.is_idc[tid] = True
                self.arity[tid] = IDC_ARITY[tok]
            elif tok == "[":
                self.is_br_open[tid] = True
            elif tok == "]":
                self.is_br_close[tid] = True
            elif tok.startswith("[") and tok.endswith("]"):
                self.is_param[tid] = True
            elif self._is_node(tok):
                self.is_leaf[tid] = True
            # Anything else -- e.g. "-", which only exists inside a stroke chain
            # or a bracket parameter -- is not a node.  Treating such tokens as
            # leaves let the decoder emit `⿱-⿰…`, which the parser then rejects,
            # so "grammar-constrained" output was not always parseable.  The
            # alphabet is defined by what the parser accepts, not by exclusion.

        # What may appear *inside* a bracket parameter.  The tokenizer writes a
        # stroke chain such as `#(-丿𠃌)` as ['[', '-', '#(P)', '#(HSg)', ']'],
        # so brackets legitimately contain primitives, the dash separator and
        # whole parameters.  Restricting the interior to parameters alone made the
        # automaton reject 93 of 400 gold labels; measured on the same images,
        # grammar-constrained decoding scored 0.44 whole-sequence while the
        # unconstrained path scored ~0.88.  Operators stay forbidden inside a
        # bracket, because allowing them let the decoder nest without bound
        # (`[#(S)#(SH)⿹一口[#(S)]…`) and run to max_len without closing.
        self.is_inner = (~self.is_idc) & (~self.is_special) & (~self.is_br_open)
        # Which operators the reference dialect ever writes immediately before a
        # bracketed stroke chain: ⿻ almost always, ⿴ in 15 of 267 k labels.
        self.op_allows_bracket = torch.zeros(n, dtype=torch.bool)
        for _tid, _tok in id_to_token.items():
            if _tok in ("⿻", "⿴"):
                self.op_allows_bracket[_tid] = True

        self._open_mask = ~self.is_special
        self._open_mask[eos_id] = False
        self._node_mask = self.is_idc | self.is_leaf | self.is_param | self.is_br_open
        self._table: dict[str, torch.Tensor] = {}
        self._adv: dict[tuple, tuple | None] = {}
        self._mt: dict[tuple, int] = {}
        self._MISS = object()

    @staticmethod
    def _is_node(tok: str) -> bool:
        """True if *tok* on its own is a complete IDS node."""
        try:
            from idsparser.parser import parse_node

            node = parse_node(tok)
        except Exception:  # noqa: BLE001
            return False
        from idsparser.parser import IDSComposite

        return not isinstance(node, IDSComposite)

    # ── transitions ─────────────────────────────────────────────────────
    @staticmethod
    def start() -> tuple[int, ...]:
        """A virtual root still waiting for its one child."""
        return (1,)

    @staticmethod
    def complete(stack, depth: int) -> bool:
        return depth == 0 and not stack

    def advance(self, stack, depth: int, tid: int):
        """State after consuming *tid*, or ``None`` when *tid* is illegal.

        ``depth > 0`` means "inside a multi-token bracket group", i.e. inside a
        stroke chain.  Such a group is a single leaf, so the slot is claimed when
        the group *closes*, not when it opens -- until ``]`` arrives we cannot
        know whether the group is a real node or an empty ``[]``.

        Memoised: a decoding step asks the same ``(stack, depth, token)`` for every
        hypothesis, every step, so the transition is computed once and the state
        is a tuple rather than a list so it can be a cache key without a copy.
        """
        key = (stack if isinstance(stack, tuple) else tuple(stack), depth, tid)
        hit = self._adv.get(key, self._MISS)
        if hit is not self._MISS:
            return hit
        out = self._advance(key[0], depth, tid)
        if len(self._adv) > 200_000:  # a long run over many distinct prefixes
            self._adv.clear()
        self._adv[key] = out
        return out

    def _advance(self, stack: tuple[int, ...], depth: int, tid: int):
        if depth > 0:
            if bool(self.is_br_close[tid]):
                if not stack:  # a leaf with nowhere to go
                    return None
                new = list(stack)
                new[-1] -= 1
                while new and new[-1] == 0:
                    new.pop()
                return tuple(new), 0
            if bool(self.is_inner[tid]):
                return stack, depth
            return None
        if bool(self.is_br_open[tid]):
            if not stack:  # complete tree, and a stroke chain is not a modifier
                return None
            return stack, 1
        if bool(self.is_param[tid]):
            return stack, 0
        if not stack or bool(self.is_br_close[tid]) or bool(self.is_special[tid]):
            return None
        new = list(stack)
        new[-1] -= 1
        if bool(self.is_idc[tid]):
            new.append(int(self.arity[tid]))
        while new and new[-1] == 0:
            new.pop()
        return tuple(new), 0

    def mask_type(self, stack, depth: int) -> int:
        """Which of the three masks applies.  ``<EOS>`` only when complete.

        Every reachable prefix is one of exactly three cases -- inside a bracket
        parameter, a complete tree, or mid-node -- so the mask is an integer, not
        a tensor.  Building a fresh mask per hypothesis per step was costing a
        ``clone()`` B*beam times every decoding step, which made constrained
        decoding the bottleneck rather than the GPU.
        """
        key = (stack if isinstance(stack, tuple) else tuple(stack), depth)
        hit = self._mt.get(key)
        if hit is not None:
            return hit
        out = 0 if depth > 0 else (1 if not key[0] else 2)
        if len(self._mt) > 200_000:
            self._mt.clear()
        self._mt[key] = out
        return out

    def mask(self, stack: list[int], depth: int, device) -> torch.Tensor:
        """Whether each token id may follow this prefix (``<EOS>`` iff complete)."""
        table = self.mask_table(device)
        return table[self.mask_type(stack, depth)]

    def mask_table(self, device) -> torch.Tensor:
        """The three masks as one ``(3, vocab)`` tensor, cached per device."""
        key = str(device)
        hit = self._table.get(key)
        if hit is not None:
            return hit
        open_mask = ~self.is_special
        open_mask[self.eos_id] = False
        complete = torch.zeros(self.vocab, dtype=torch.bool)
        complete[self.eos_id] = True
        node = self.is_idc | self.is_leaf | self.is_param | self.is_br_open
        # Inside a bracket parameter: stroke primitives, the dash separator and
        # complete parameters are legal, `]` closes it.  Operators are not -- that
        # is what let the decoder nest without bound and run to max_len.  Allowing
        # only parameters here rejected stroke chains like `#(-丿𠃌)` and cost
        # 93 of 400 gold labels.
        inner = self.is_inner | self.is_br_close
        table = torch.stack([inner, complete, node]).to(device)
        self._table[key] = table
        return table


@torch.no_grad()
def _dec_input(dec, seq: torch.Tensor, T: int, bbox_t):
    """Token + position (+ layout) input for the beam's manual decoder forward."""
    x = dec.token_embed(seq) + dec.pos_embed[:, :T, :]
    if bbox_t is not None and getattr(dec, "bbox_mode", "embed") == "embed":
        x = x + dec.bbox_mlp(bbox_t)
    return x


def _dec_mem_bias(dec, bbox_t, n_tokens: int):
    """Additive cross-attention bias for the region-bias layout mode, or None."""
    if bbox_t is None or getattr(dec, "bbox_mode", "embed") != "bias":
        return None
    return dec.region_bias(bbox_t, n_tokens)


def constrained_beam(
    model,
    images: torch.Tensor,
    id_to_token: dict[int, str],
    bos_id: int,
    eos_id: int,
    beam: int = 5,
    max_len: int = 96,
    len_alpha: float = 0.0,
    grammar: IdsGrammar | None = None,
    return_n: int = 1,
    memory: torch.Tensor | None = None,
    diverse: bool = False,
    dialect_mask: bool = False,
    bigram_allow: torch.Tensor | None = None,
    parts: list | None = None,
    use_bbox: bool | None = None,
    start_tokens: list[int] | None = None,
):
    """Beam search over well-formed IDS only; returns sequences ending in EOS.

    ``return_n = 1`` gives ``list[list[int]]``, the best parse per image.
    ``return_n = K`` gives ``list[list[list[int]]]``, the K best *completed*
    parses per image -- which is what the structured loss needs, because the
    correct spelling is frequently present in the beam but not ranked first.

    ``diverse`` breaks ties by *spelling*: the K returned parses are chosen to
    have distinct canonical forms.  Plain top-K is nearly useless for a
    multi-hypothesis loss, because beam neighbours usually differ only in their
    last token and can still collapse to the same string.  Since the metric
    accepts any equivalent spelling, the K slots should cover different
    spellings rather than near-duplicates of the best one.
    """
    gram = grammar or IdsGrammar(id_to_token, eos_id)
    # `images` may be None when the caller already has the memory (e.g. several
    # test-time views); take the device and batch size from whatever is present.
    probe = memory if memory is not None else images
    if probe is None and parts:
        probe = parts[0][1][0]
    if isinstance(probe, (list, tuple)):
        probe = probe[0]
    device = probe.device
    B = images.shape[0] if images is not None else probe.shape[0]

    # Ensemble members carry their own weights *and* their own memory, so their rows
    if use_bbox is None:
        # A model trained with the layout feature must be decoded with it too.
        use_bbox = bool(getattr(model, "uses_bbox", False))
    # have to be expanded by the beam exactly like the primary model's do.
    if parts is not None:
        parts = [(m, [mm.repeat_interleave(beam, dim=0) for mm in mlist])
                 for m, mlist in parts]

    # One memory tensor, or several views of the same image.  With several, the
    # per-step distribution is the mean of the views' probabilities: an average of
    # *distributions*, not of candidates, so a hypothesis has to be plausible under
    # every view to keep its score.  The one-view path is unchanged bit for bit.
    raw_mem = memory if memory is not None else model.encoder(images)
    mems = [m.repeat_interleave(beam, dim=0) for m in
            (raw_mem if isinstance(raw_mem, (list, tuple)) else [raw_mem])]
    seq = torch.full((B * beam, 1), bos_id, dtype=torch.long, device=device)
    if start_tokens:
        # A forced prefix (e.g. the output-dialect marker) is fed to the decoder but
        # never advances the grammar: it is not part of the IDS tree.
        extra = torch.tensor(list(start_tokens), dtype=torch.long, device=device)
        seq = torch.cat([seq, extra.view(1, -1).repeat(B * beam, 1)], dim=1)
    scores = torch.full((B * beam,), float("-inf"), device=device)
    scores[::beam] = 0.0
    states: list[list[int]] = [gram.start() for _ in range(B * beam)]
    depths = [0] * (B * beam)
    alive = torch.zeros(B * beam, dtype=torch.bool, device=device)
    alive[::beam] = True
    best_done: list[list[tuple[float, list[int]]]] = [[] for _ in range(B)]
    # Per-hypothesis layout state: where the next token belongs (model/ids_geom.py).
    walkers = [SlotWalker() for _ in range(B * beam)]
    box_hist: list[list[tuple]] = [[ROOT] for _ in range(B * beam)]

    for _ in range(max_len - 1):
        if not alive.any():
            break
        T = seq.shape[1]
        if use_bbox:
            # Dead hypotheses keep a shorter history than the live ones (their row is
            # never used, but the tensor has to be rectangular): pad with their last
            # known box rather than dropping them.
            rows = []
            for hbox in box_hist:
                row = list(hbox[:T])
                while len(row) < T:
                    row.append(row[-1] if row else ROOT)
                rows.append(row)
            bbox_t = torch.tensor(rows, dtype=torch.float, device=device)
        else:
            bbox_t = None
        cmask = model.decoder._causal_mask(T, device)
        if parts is not None:
            # Different *models* on the same tokenizer: average their per-step
            # probabilities.  This is an ensemble, not a view average -- each part
            # carries its own weights and its own memory, so the decoders disagree
            # and the mean is a better-calibrated distribution than either alone.
            probs = None
            n_parts = 0
            for m, mlist in parts:
                cm = m.decoder._causal_mask(T, device)
                for mem in mlist:
                    x = _dec_input(m.decoder, seq, T, bbox_t)
                    mb = _dec_mem_bias(m.decoder, bbox_t, mem.shape[1])
                    for block in m.decoder.blocks:
                        x = block(x, mem, self_mask=cm, mem_bias=mb)
                    logits = m.decoder.lm_head(m.decoder.norm(x))[:, -1, :]
                    p = torch.softmax(logits.float(), dim=-1)
                    probs = p if probs is None else probs + p
                    n_parts += 1
            logp = torch.log(probs / n_parts + 1e-9)
        elif len(mems) == 1:
            x = _dec_input(model.decoder, seq, T, bbox_t)
            mb = _dec_mem_bias(model.decoder, bbox_t, mems[0].shape[1])
            for block in model.decoder.blocks:
                x = block(x, mems[0], self_mask=cmask, mem_bias=mb)
            logits = model.decoder.lm_head(model.decoder.norm(x))[:, -1, :]
            logp = torch.log_softmax(logits.float(), dim=-1)
        else:
            probs = None
            for mem in mems:
                x = _dec_input(model.decoder, seq, T, bbox_t)
                mb = _dec_mem_bias(model.decoder, bbox_t, mem.shape[1])
                for block in model.decoder.blocks:
                    x = block(x, mem, self_mask=cmask, mem_bias=mb)
                logits = model.decoder.lm_head(model.decoder.norm(x))[:, -1, :]
                p = torch.softmax(logits.float(), dim=-1)
                probs = p if probs is None else probs + p
            logp = torch.log(probs / len(mems) + 1e-9)

        # A complete tree can only be followed by <EOS>.  Settle those here:
        # letting them compete for a beam slot against still-open hypotheses
        # would always lose them, and then nothing would ever finish.
        for h in range(B * beam):
            if alive[h] and gram.complete(states[h], depths[h]):
                sc = float(scores[h] + logp[h, eos_id])
                b = h // beam
                norm = sc / max(1.0, (T + 1) ** len_alpha)
                best_done[b].append((norm, seq[h].tolist() + [eos_id]))
                alive[h] = False
                scores[h] = float("-inf")

        if not alive.any():
            break

        # A finished candidate already beats every hypothesis still open, so no
        # further step can improve on it.  The comparison is conservative: an open
        # hypothesis is charged the current prefix length as its normaliser while
        # it will actually end longer, so the bound can only be too high, never too
        # low.  Without this the search runs until the last stubborn hypothesis
        # emits <EOS>, which is where most of the remaining steps went.
        if all(len(done) >= beam for done in best_done):
            alive_best = scores.view(B, beam).max(1).values / max(1.0, seq.shape[1] ** len_alpha)
            if all(sorted((s for s, _ in done), reverse=True)[beam - 1] >= float(alive_best[b])
                   for b, done in enumerate(best_done)):
                break

        table = gram.mask_table(device)
        types = torch.tensor(
            [gram.mask_type(states[h], depths[h]) for h in range(B * beam)],
            dtype=torch.long,
            device=device,
        )
        allow = table[types]
        allow[~alive] = False
        if bigram_allow is not None:
            # Only token pairs the training dialect actually contains may follow one
            # another.  None of the 4,405 holdout gold labels violates this, so it
            # cannot remove a correct answer, while it rules out the 3.6% of
            # predictions that are unseen pairs (`tools/bigram_audit.py`).
            prev = seq[:, -1]
            has_prev = prev != bos_id
            if bool(has_prev.any()):
                allow[has_prev] = allow[has_prev] & bigram_allow.to(device)[prev[has_prev]]
        if dialect_mask:
            # A bracketed stroke chain may only follow the operators the reference
            # dialect ever uses before one.  Auditing 267 k training labels
            # (`tools/dialect_audit.py`) leaves exactly two: ⿻ (25,126 times) and ⿴
            # (15).  Every other operator-before-bracket form the decoder produced
            # was therefore wrong by construction, and 419 of the best model's 1,258
            # misses were exactly that shape.
            prev = seq[:, -1]
            bad_prev = gram.is_idc.to(device)[prev] & ~gram.op_allows_bracket.to(device)[prev]
            if bool(bad_prev.any()):
                allow[bad_prev] = allow[bad_prev] & ~gram.is_br_open.to(device)[None, :]
        cand = scores.unsqueeze(1) + logp.masked_fill(~allow, float("-inf"))

        flat = cand.view(B, beam * cand.shape[1])
        topk_s, topk_i = flat.topk(beam, dim=1)
        parent = torch.div(topk_i, cand.shape[1], rounding_mode="floor")
        token = topk_i % cand.shape[1]

        # Gather the parent hypotheses in one op instead of copying B*beam rows.
        src_idx = (torch.arange(B, device=device)[:, None] * beam + parent).reshape(-1)
        new_seq = torch.zeros((B * beam, T + 1), dtype=torch.long, device=device)
        new_seq[:, :T] = seq[src_idx]
        new_seq[:, T] = token.reshape(-1)

        new_score = topk_s.reshape(-1)
        new_states: list[list[int]] = [gram.start() for _ in range(B * beam)]
        new_depths = [0] * (B * beam)
        new_alive = torch.zeros(B * beam, dtype=torch.bool, device=device)
        valid = torch.zeros(B * beam, dtype=torch.bool, device=device)

        packed = torch.stack(
            [torch.isfinite(new_score).to(torch.long), new_seq[:, T], src_idx], dim=1
        ).cpu().tolist()  # one device-to-host sync instead of three
        new_states = [gram.start() for _ in range(B * beam)]
        new_depths = [0] * (B * beam)
        new_alive = torch.zeros(B * beam, dtype=torch.bool, device=device)
        valid = torch.zeros(B * beam, dtype=torch.bool, device=device)
        new_walkers = [None] * (B * beam)
        new_box_hist = [h for h in box_hist[: B * beam]] if use_bbox else []
        for h in range(B * beam):
            finite, tid, src = packed[h]
            if not finite:
                continue
            st = gram.advance(states[src], depths[src], tid)
            if st is None:
                continue
            new_states[h] = st[0]
            new_depths[h] = st[1]
            valid[h] = True
            if use_bbox:
                # Copy the parent's layout state: several children can share one
                # parent, and each needs its own walker.
                w = copy.deepcopy(walkers[src])
                w.feed(id_to_token.get(int(tid), ""))
                new_walkers[h] = w
                new_box_hist[h] = box_hist[src][:T] + [w.current()]
            if tid != eos_id:
                new_alive[h] = True
        new_score = torch.where(valid, new_score, torch.full_like(new_score, float("-inf")))

        seq = new_seq
        scores = new_score
        alive = new_alive
        states = new_states
        depths = new_depths
        if use_bbox:
            walkers = new_walkers
            box_hist = new_box_hist

    out: list[list[int]] = []
    out_n: list[list[list[int]]] = []
    for b in range(B):
        cands: list[list[int]] = []
        if best_done[b]:
            best_done[b].sort(key=lambda x: -x[0])
            for _, s in best_done[b]:
                cands.append(s[: s.index(eos_id) + 1])
        else:
            best_h, best_sc = None, -1e18
            for k in range(beam):
                h = b * beam + k
                if not alive[h] or not torch.isfinite(scores[h]):
                    continue
                sc = float(scores[h]) / max(1.0, seq.shape[1] ** len_alpha)
                if sc > best_sc:
                    best_sc, best_h = sc, h
            fallback = [bos_id, eos_id] if best_h is None else seq[best_h].tolist() + [eos_id]
            cands.append(fallback)
        if return_n > 1:
            picked = _pick_diverse(cands, return_n, id_to_token) if diverse else cands[:return_n]
            while len(picked) < return_n:
                picked.append(picked[0] if picked else cands[0])
            out_n.append(picked[:return_n])
        else:
            out.append(cands[0])
    return out_n if return_n > 1 else out


def _pick_diverse(cands: list[list[int]], n: int, id_to_token: dict[int, str]) -> list[list[int]]:
    """Take the best *n* candidates that spell the glyph differently.

    Candidates already arrive sorted by score.  A candidate is skipped when its
    decoded tree is already represented, so the kept set spans different
    bracketings and granularities instead of one spelling repeated with
    inconsequential token differences.
    """
    from tools.target_set import canonical_form

    seen: set[str] = set()
    out: list[list[int]] = []
    fallback: list[list[int]] = []
    for c in cands:
        text = "".join(id_to_token.get(t, "") for t in c)
        text = text.replace("<BOS>", "").replace("<EOS>", "").replace("<PAD>", "")
        fallback.append(c)
        try:
            key = canonical_form(text)
        except Exception:  # noqa: BLE001
            key = text
        if not text or key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) >= n:
            return out
    for c in fallback:
        if len(out) >= n:
            break
        if c not in out:
            out.append(c)
    return out


__all__ = ["IdsGrammar", "constrained_beam", "IDC_ARITY"]
