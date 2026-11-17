"""A token-bigram constraint built from the training labels.

The bracket rule of `tools/dialect_audit.py` was one instance of a general fact: the
model occasionally writes *sequences* that the reference dialect never contains.  The
training labels define 7,801 distinct token bigrams out of 235^2 = 55,225 possible
pairs, and `tools/bigram_audit.py` shows that **none of the 4,405 holdout gold labels
contains a bigram outside that set** -- so forbidding the others cannot remove a
correct answer, while 3.6% of the model's predictions are exactly such pairs and are
therefore wrong by construction.

The constraint is applied inside the beam (as a mask on the next token given the
previous one), not as a post-hoc filter, so the search reallocates its beam slots to
sequences that the dialect can actually produce.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


def build_bigram_allow(labels: str | Path, tok, max_len: int = 96) -> torch.Tensor:
    """(vocab, vocab) bool matrix: may token ``j`` follow token ``i``?"""
    allow = torch.zeros((tok.vocab_size, tok.vocab_size), dtype=torch.bool)
    specials = {tok.bos_id, tok.eos_id, tok.pad_id}
    n = 0
    for line in Path(labels).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        ids = [t for t in tok.encode(json.loads(line)["ids"], max_len=max_len) if t not in specials]
        for a, b in zip(ids, ids[1:]):
            allow[a, b] = True
        n += 1
    # A start-of-sequence step has no previous token; the caller does not apply the
    # mask there, but keep the diagonal-free matrix honest about what it covers.
    if n == 0:
        allow[:] = True
    return allow


def coverage(allow: torch.Tensor) -> float:
    return float(allow.sum()) / float(allow.numel())
