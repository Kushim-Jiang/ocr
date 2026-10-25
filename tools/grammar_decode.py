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

Bracketed parameters (``⿰[1:2]AB``) are opaque modifiers -- allowed anywhere,
never counted as a node -- so the automaton is exact for the ~91% of labels
without them and merely permissive for the rest.
"""

from __future__ import annotations

import torch

IDC_ARITY = {
    "⿰": 2, "⿱": 2, "⿲": 3, "⿳": 3,
    "⿴": 2, "⿵": 2, "⿶": 2, "⿷": 2,
    "⿸": 2, "⿹": 2, "⿺": 2, "⿻": 2,
    "⿼": 2, "⿽": 2, "⿾": 2, "⿿": 2,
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
            else:
                self.is_leaf[tid] = True

        self._open_mask = ~self.is_special
        self._open_mask[eos_id] = False
        self._node_mask = self.is_idc | self.is_leaf | self.is_param | self.is_br_open
        self._cache: dict[tuple[tuple[int, ...], int], torch.Tensor] = {}

    # ── transitions ─────────────────────────────────────────────────────
    @staticmethod
    def start() -> list[int]:
        """A virtual root still waiting for its one child."""
        return [1]

    @staticmethod
    def complete(stack: list[int], depth: int) -> bool:
        return depth == 0 and not stack

    def advance(self, stack: list[int], depth: int, tid: int):
        """State after consuming *tid*, or ``None`` when *tid* is illegal."""
        if depth > 0:
            if bool(self.is_br_close[tid]):
                return stack, 0
            if bool(self.is_special[tid]):
                return None
            return stack, depth
        if bool(self.is_br_open[tid]):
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
        return new, 0

    def mask(self, stack: list[int], depth: int, device) -> torch.Tensor:
        """Whether each token id may follow this prefix (``<EOS>`` iff complete)."""
        key = (tuple(stack), depth)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if depth > 0:
            m = self._open_mask.clone()
        elif not stack:
            m = torch.zeros(self.vocab, dtype=torch.bool)
            m[self.eos_id] = True
        else:
            m = self._node_mask.clone()
        self._cache[key] = m
        return m


@torch.no_grad()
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
):
    """Beam search over well-formed IDS only; returns sequences ending in EOS.

    ``return_n = 1`` gives ``list[list[int]]``, the best parse per image.
    ``return_n = K`` gives ``list[list[list[int]]]``, the K best *completed*
    parses per image -- which is what the structured loss needs, because the
    correct spelling is frequently present in the beam but not ranked first.
    """
    device = images.device
    B = images.shape[0]
    gram = grammar or IdsGrammar(id_to_token, eos_id)

    mem = model.encoder(images).repeat_interleave(beam, dim=0)
    seq = torch.full((B * beam, 1), bos_id, dtype=torch.long, device=device)
    scores = torch.full((B * beam,), float("-inf"), device=device)
    scores[::beam] = 0.0
    states: list[list[int]] = [gram.start() for _ in range(B * beam)]
    depths = [0] * (B * beam)
    alive = torch.zeros(B * beam, dtype=torch.bool, device=device)
    alive[::beam] = True
    best_done: list[list[tuple[float, list[int]]]] = [[] for _ in range(B)]

    for _ in range(max_len - 1):
        if not alive.any():
            break
        T = seq.shape[1]
        x = model.decoder.token_embed(seq) + model.decoder.pos_embed[:, :T, :]
        cmask = model.decoder._causal_mask(T, device)
        for block in model.decoder.blocks:
            x = block(x, mem, self_mask=cmask)
        logits = model.decoder.lm_head(model.decoder.norm(x))[:, -1, :]
        logp = torch.log_softmax(logits.float(), dim=-1)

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

        allow = torch.empty((B * beam, gram.vocab), dtype=torch.bool, device=device)
        for h in range(B * beam):
            if alive[h]:
                allow[h] = gram.mask(states[h], depths[h], device)
            else:
                allow[h] = False
        cand = scores.unsqueeze(1) + logp.masked_fill(~allow, float("-inf"))

        flat = cand.view(B, beam * cand.shape[1])
        topk_s, topk_i = flat.topk(beam, dim=1)
        parent = torch.div(topk_i, cand.shape[1], rounding_mode="floor")
        token = topk_i % cand.shape[1]

        new_seq = torch.zeros((B, beam, T + 1), dtype=torch.long, device=device)
        new_score = torch.full((B, beam), float("-inf"), device=device)
        new_states: list[list[int]] = [gram.start() for _ in range(B * beam)]
        new_depths = [0] * (B * beam)
        new_alive = torch.zeros(B * beam, dtype=torch.bool, device=device)

        for b in range(B):
            base = b * beam
            k_out = 0
            for j in range(beam):
                if k_out >= beam or not torch.isfinite(topk_s[b, j]):
                    break
                src = base + int(parent[b, j])
                tid = int(token[b, j])
                st = gram.advance(states[src], depths[src], tid)
                if st is None:
                    continue
                h = base + k_out
                new_seq[b, k_out, :T] = seq[src]
                new_seq[b, k_out, T] = tid
                new_score[b, k_out] = topk_s[b, j]
                new_states[h] = st[0]
                new_depths[h] = st[1]
                new_alive[h] = True
                k_out += 1

        seq = new_seq.view(B * beam, T + 1)
        scores = new_score.view(B * beam)
        alive = new_alive
        states = new_states
        depths = new_depths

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
            while len(cands) < return_n:
                cands.append(cands[0])
            out_n.append(cands[:return_n])
        else:
            out.append(cands[0])
    return out_n if return_n > 1 else out


__all__ = ["IdsGrammar", "constrained_beam", "IDC_ARITY"]
