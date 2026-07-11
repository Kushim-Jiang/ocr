"""
Semantic loss for the IDS OCR model.

This loss extends token-level cross-entropy with two structural rules:

1. Illegal IDS penalty — if the model's greedy decode is not a valid
   single IDS expression (e.g. operator operand count mismatch), the loss
   for that sample is multiplied by ``illegal_penalty``.
2. Equivalence bonus — if the greedy decode differs from the target but
   represents an equivalent IDS tree (same-operator rebracketing,
   ternary→binary expansion, CJK-stroke equivalences, etc.), the loss for
   that sample is set to 0.

The equivalence theorems are taken directly from ``idsparser/parser.py``.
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


class SemanticLoss(nn.Module):
    """Cross-entropy with structural IDS penalties and equivalence bonus.

    Parameters
    ----------
    tokenizer : IDSTokenizer
        Used to decode greedy token sequences for structural checks.
    ignore_index : int, optional
        Token id to mask out (defaults to ``tokenizer.pad_id``).
    operator_weight : float
        Extra weight for operator / bracket / connector tokens.
    illegal_penalty : float
        Multiplier applied when the greedy output is not a valid IDS.
    use_equivalence : bool
        If True, set the per-sample loss to 0 when the greedy output is
        structurally equivalent to the target.
    ids_db_path : str | Path | None
        Optional path to an IDS lv0 file (e.g. ``ids/ids_lv0.txt``).  When
        provided, leaf characters are resolved through the database before
        equivalence checking.  For training data that is already resolved
        to primitives, this is usually unnecessary.
    label_smoothing : float
        Label smoothing factor (0 = no smoothing).
    """

    def __init__(
        self,
        tokenizer: "IDSTokenizer",
        ignore_index: int | None = None,
        operator_weight: float = 2.0,
        illegal_penalty: float = 100.0,
        use_equivalence: bool = True,
        ids_db_path: str | Path | None = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index if ignore_index is not None else tokenizer.pad_id
        self.operator_weight = operator_weight
        self.illegal_penalty = illegal_penalty
        self.use_equivalence = use_equivalence
        self.label_smoothing = label_smoothing

        # Map operator characters to their actual token ids for weighting.
        self._operator_ids: set[int] = set()
        for cp in list(range(0x2FF0, 0x3000)) + [ord("["), ord("]"), ord("-")]:
            ch = chr(cp)
            if ch in tokenizer._token_to_id:
                self._operator_ids.add(tokenizer._token_to_id[ch])

        # Optional IDS database for resolving character leaves.
        self._db = None
        if ids_db_path is not None and Path(ids_db_path).exists():
            from idsparser.parser import load_ids

            self._db = load_ids(ids_db_path)

    def _decode(self, token_ids: torch.Tensor) -> str:
        """Decode a 1-D token-id tensor to an IDS string, stripping specials."""
        ids = token_ids.detach().cpu().tolist()
        return self.tokenizer.decode(ids, strip_special=True)

    def _compute_token_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return per-token loss tensor of shape (B, T)."""
        B, T, V = logits.shape

        if self.label_smoothing > 0:
            log_probs = logits.log_softmax(dim=-1)
            smoothed = torch.full_like(log_probs, self.label_smoothing / (V - 1))
            # scatter_ needs a LongTensor of the same shape as log_probs for the last dim
            smoothed.scatter_(-1, target.unsqueeze(-1), 1.0 - self.label_smoothing)
            per_token = -(smoothed * log_probs).sum(dim=-1)
        else:
            per_token = F.cross_entropy(logits.reshape(-1, V), target.reshape(-1), reduction="none").view(B, T)

        # Weight operator tokens more heavily.
        weights = torch.ones_like(per_token)
        for op_id in self._operator_ids:
            weights[target == op_id] = self.operator_weight

        mask = target != self.ignore_index
        return per_token * weights * mask

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B, T, V = logits.shape
        token_loss = self._compute_token_loss(logits, target)
        mask = target != self.ignore_index
        per_seq = token_loss.sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        # Greedy-decode both predictions and targets for structural checks.
        with torch.no_grad():
            pred_ids = logits.argmax(dim=-1)
            pred_strs = [self._decode(pred_ids[i]) for i in range(B)]
            tgt_strs = [self._decode(target[i]) for i in range(B)]

            illegal = torch.tensor(
                [not is_valid_ids(s) for s in pred_strs],
                dtype=torch.bool,
                device=logits.device,
            )
            equivalent = torch.tensor(
                [self.use_equivalence and ids_tree_equivalent(p, t, self._db) for p, t in zip(pred_strs, tgt_strs)],
                dtype=torch.bool,
                device=logits.device,
            )

        # Apply penalties / bonuses on the per-sequence loss.
        adjusted = per_seq
        if self.illegal_penalty != 1.0:
            adjusted = torch.where(illegal, adjusted * self.illegal_penalty, adjusted)
        if self.use_equivalence:
            adjusted = torch.where(equivalent, torch.zeros_like(adjusted), adjusted)

        return adjusted.mean()
