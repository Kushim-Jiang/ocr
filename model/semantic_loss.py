"""
Semantic loss for the IDS OCR model.

This loss extends token-level cross-entropy with IDS-tree similarity:

1. Computes per-token cross-entropy loss (with operator weighting).
2. Greedy-decodes the prediction to an IDS string, parses it into a tree,
   and computes ``_tree_similarity(pred, target)`` — a continuous score
   in ``[0, 1]`` that reflects structural stroke-level similarity
   (operator equivalence groups, stroke primitive swaps H↔T, D↔N, S↔Sg,
   etc.).
3. Scales the per-sample CE loss by ``1 - similarity``, so that more
   similar predictions get a lower loss.

This is a *continuous* replacement for hard equivalence bonuses / illegal
penalties — the model is rewarded for any structurally close prediction,
not just exact matches or a small set of equivalent forms.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from idsparser.parser import (
    IDSParseError,
    IDSComposite,
    IDSLeaf,
    _expand_equivalents,
    _node_to_tree_str,
    _tree_similarity,
    parse_node,
    parse_node_with_pos,
)

if TYPE_CHECKING:
    from model.tokenizer import IDSTokenizer


# ── IDS structural helpers ───────────────────────────────────────────────


def is_valid_ids(s: str) -> bool:
    """Return True if *s* is a single, fully consumed IDS expression."""
    if not s:
        return False
    try:
        _, pos = parse_node_with_pos(s)
        return pos == len(s)
    except IDSParseError:
        return False


def _resolve_with_equivalents(node, depth: int = 200, db=None, visiting=None):
    """Recursively resolve a node and generate equivalent tree forms.

    Applies the equivalence theorems from ``idsparser.parser._expand_equivalents``
    at every composite node, and optionally resolves leaf characters through
    the provided ``IDSDB``.
    """
    if visiting is None:
        visiting = set()
    if depth <= 0:
        return [node]

    if isinstance(node, IDSLeaf):
        leaf_key = node.char + (node.suffix if node.suffix else "*")
        if db is not None and leaf_key in db._data and leaf_key not in visiting:
            new_visiting = visiting | {leaf_key}
            results: list = []
            for expr in db._data[leaf_key]:
                results.extend(_resolve_with_equivalents(expr.node, depth - 1, db, new_visiting))
            return results if results else [node]
        return [node]

    if isinstance(node, IDSComposite) and len(node.children) >= 2:
        alternatives = [node] + _expand_equivalents(node)
        results = []
        for alt in alternatives:
            child_resolved = [_resolve_with_equivalents(c, depth - 1, db, visiting) for c in alt.children]
            for combo in product(*child_resolved):
                results.append(IDSComposite(alt.operator, combo, bracket_param=alt.bracket_param))
        return results

    # Primitives, brackets, refs, and malformed composites are terminal.
    return [node]


def ids_tree_equivalent(a: str, b: str, db=None) -> bool:
    """Return True if IDS trees *a* and *b* are structurally equivalent.

    Equivalence includes same-operator rebracketing, ternary→binary
    expansion, and primitive stroke equivalences (H/T, D/N, S/Sg) as
    defined in ``idsparser.parser._tree_similarity``.
    """
    try:
        na = parse_node(a)
        nb = parse_node(b)
    except IDSParseError:
        return False

    if _node_to_tree_str(na) == _node_to_tree_str(nb):
        return True

    ra = _resolve_with_equivalents(na, depth=200, db=db)
    rb = _resolve_with_equivalents(nb, depth=200, db=db)

    for x in ra:
        for y in rb:
            if _tree_similarity(x, y) >= 1.0 - 1e-9:
                return True
    return False


# ── Loss module ────────────────────────────────────────────────────────


class TreeSimilarityLoss(nn.Module):
    """Cross-entropy with optional tree-similarity shaping.

    ``mode="ce"`` (default)
        Weighted token cross-entropy only.  This is a proper likelihood
        objective: it is differentiable everywhere and its value is
        comparable between runs that share a vocabulary.

    ``mode="similarity"``
        Legacy objective ``CE × (1 − tree_similarity(pred, target))``.
        Kept for reproducing older runs.  Note that the factor is computed
        from the model's own greedy argmax, so it down-weights exactly the
        samples the model is already getting right and drives the loss to
        zero for correct predictions.

    Invalid-output penalties are *reported* (``last_invalid_rate``) rather
    than added to the loss: a constant added to the loss has no gradient and
    only makes the number incomparable with other runs.
    """

    def __init__(
        self,
        tokenizer: "IDSTokenizer",
        ignore_index: int | None = None,
        operator_weight: float = 2.0,
        label_smoothing: float = 0.0,
        illegal_penalty: float = 0.0,
        mode: str = "ce",
    ):
        super().__init__()
        if mode not in ("ce", "similarity"):
            raise ValueError(f"unknown loss mode: {mode}")
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index if ignore_index is not None else tokenizer.pad_id
        self.operator_weight = operator_weight
        self.label_smoothing = label_smoothing
        self.illegal_penalty = illegal_penalty
        self.mode = mode
        self.last_invalid_rate: float | None = None

        # Map operator characters to token ids for weighting.
        self._operator_ids: set[int] = set()
        for cp in list(range(0x2FF0, 0x3000)) + [ord("["), ord("]"), ord("-")]:
            ch = chr(cp)
            if ch in tokenizer._token_to_id:
                self._operator_ids.add(tokenizer._token_to_id[ch])

    # ── helpers ─────────────────────────────────────────────────────

    def _decode(self, token_ids: torch.Tensor) -> str:
        """Decode a 1-D token-id tensor to an IDS string, stripping specials."""
        ids = token_ids.detach().cpu().tolist()
        return self.tokenizer.decode(ids, strip_special=True)

    def _is_valid_ids(self, s: str) -> bool:
        """True if *s* is a single, fully-consumed IDS expression."""
        if not s:
            return False
        try:
            _, pos = parse_node_with_pos(s)
            return pos == len(s)
        except IDSParseError:
            return False

    def _ce_per_token(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-token CE loss, shape (B, T)."""
        B, T, V = logits.shape

        if self.label_smoothing > 0:
            log_probs = logits.log_softmax(dim=-1)
            smoothed = torch.full_like(log_probs, self.label_smoothing / (V - 1))
            smoothed.scatter_(-1, target.unsqueeze(-1), 1.0 - self.label_smoothing)
            per_token = -(smoothed * log_probs).sum(dim=-1)
        else:
            per_token = F.cross_entropy(logits.reshape(-1, V), target.reshape(-1), reduction="none").view(B, T)

        # Operator weighting
        weights = torch.ones_like(per_token)
        for op_id in self._operator_ids:
            weights[target == op_id] = self.operator_weight

        mask = target != self.ignore_index
        return per_token * weights * mask

    # ── forward ──────────────────────────────────────────────────────

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B, T, V = logits.shape

        # 1) Per-token CE loss
        token_loss = self._ce_per_token(logits, target)
        mask = target != self.ignore_index
        ce_per_seq = token_loss.sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # (B,)

        if self.mode == "ce":
            return ce_per_seq.mean()

        # 2) Legacy shaping: scale CE by structural dissimilarity.
        with torch.no_grad():
            pred_ids = logits.argmax(dim=-1)  # (B, T)
            scale = torch.ones(B, device=logits.device)
            n_invalid = 0

            for i in range(B):
                pred_str = self._decode(pred_ids[i])
                tgt_str = self._decode(target[i])

                if not self._is_valid_ids(pred_str):
                    n_invalid += 1
                    scale[i] = 1.0
                elif not self._is_valid_ids(tgt_str):
                    pass  # keep CE as-is
                else:
                    try:
                        sim = _tree_similarity(parse_node(pred_str), parse_node(tgt_str))
                    except IDSParseError:
                        sim = 0.0
                    scale[i] = max(1.0 - sim, 0.0)

            self.last_invalid_rate = n_invalid / max(1, B)

        return (ce_per_seq * scale).mean()
