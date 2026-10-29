"""The metric audit has to agree with the two metrics it is auditing.

``tools/metric_audit.py`` decides whether a prediction is correct "by tokens"
or "by glyph", so a mistake in either test would misreport the gap between the
two reference conventions -- the exact number that decides what the project is
allowed to claim.  These tests pin the four cells on cases where the answer is
known by construction.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer
from tools.metric_audit import audit, injectivity, trainer_slice
from tools.target_set import token_equal

LABELS = ["⿰木又", "⿱木又", "⿰木土", "⿲木又寸"]


def _tok() -> IDSTokenizer:
    return IDSTokenizer.from_labels(LABELS)


def test_identical_strings_land_in_both() -> None:
    rows = [{"pred": "⿰木又", "gold": "⿰木又"}]
    cell = audit(rows, _tok(), examples=0)["cell"]
    assert cell[(True, True)] == 1


def test_rebracketed_spelling_is_glyph_only() -> None:
    rows = [{"pred": "⿲木又寸", "gold": "⿰木⿰又寸"}]
    cell = audit(rows, _tok(), examples=0)["cell"]
    assert cell[(True, False)] == 1


def test_different_parts_land_in_neither() -> None:
    rows = [{"pred": "⿰木土", "gold": "⿰木又"}]
    cell = audit(rows, _tok(), examples=0)["cell"]
    assert cell[(False, False)] == 1


def test_token_equal_ignores_glyph_equivalence() -> None:
    # The two tests must be genuinely independent: token equality is a string
    # property of the tokenizer, not a second spelling of same_glyph.
    tok = _tok()
    assert token_equal(tok, "⿰木又", "⿰木又")
    assert not token_equal(tok, "⿲木又寸", "⿰木⿰又寸")


def test_injectivity_reports_distinct_labels() -> None:
    rep = injectivity(LABELS, _tok())
    assert rep["labels"] == 4
    assert rep["distinct_token_seqs"] == 4
    assert rep["colliding_groups"] == 0


def test_trainer_slice_matches_the_trainers_own_shuffle() -> None:
    # tools/train_gen.py does random.Random(seed).shuffle(hold_rows) and takes
    # the head, so the slice must be that same permutation, not a sample.
    import random

    order = list(range(50))
    random.Random(11).shuffle(order)
    assert trainer_slice(10, 11, 50) == set(order[:10])
    assert trainer_slice(50, 11, 50) == set(range(50))
    assert len(trainer_slice(20, 7, 50)) == 20
