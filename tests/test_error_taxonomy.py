"""The error taxonomy must classify the way its own docstring claims.

An error taxonomy is only useful if each class is disjoint and means one thing;
a class that quietly swallows a different failure sends the next experiment
after the wrong defect.  These tests pin one example per class, plus the two
properties that make the report readable: the classes partition the errors, and
``operand_swap`` really is "children reversed at exactly one node".
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.error_taxonomy import CLASSES, classify, root_operator, strict_parse


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("⿰木又", "⿰木又", "correct"),
        ("⿲木又寸", "⿰木⿰又寸", "correct"),
        ("⿰又木", "⿰木又", "operand_swap"),
        ("⿱木又", "⿰木又", "same_parts"),
        ("木", "⿰木又", "parts_missing"),
        ("⿰木⿰又又", "⿰木又", "parts_extra"),
        ("⿰木土", "⿰木又", "parts_substituted"),
        ("⿰木土", "⿰木⿱又寸", "parts_mixed"),
        ("⿰木", "⿰木又", "unparsable"),
    ],
)
def test_each_class_has_an_example(pred: str, gold: str, expected: str) -> None:
    assert classify(pred, gold) == expected


def test_every_verdict_is_a_declared_class() -> None:
    pairs = [
        ("⿰木又", "⿰木又"),
        ("⿰又木", "⿰木又"),
        ("木", "⿰木又"),
        ("⿰木", "⿰木又"),
        ("⿰木土", "⿰木又"),
    ]
    for pred, gold in pairs:
        assert classify(pred, gold) in CLASSES


def test_deep_swap_inside_a_nested_tree_is_still_operand_swap() -> None:
    # Reversal happens one level down; the parts and the root are unchanged, so
    # this must not fall through to the vaguer ``same_parts``.
    assert classify("⿰木⿱又土", "⿰木⿱土又") == "operand_swap"


def test_strict_parse_rejects_trailing_input() -> None:
    # ``parse_node`` alone stops after ``⿰木又`` and would call this well formed.
    with pytest.raises(ValueError):
        strict_parse("⿰木又又")


def test_root_operator() -> None:
    assert root_operator("⿰木又") == "⿰"
    assert root_operator("木") == "leaf"
    assert root_operator("⿰木") == "unparsable"
