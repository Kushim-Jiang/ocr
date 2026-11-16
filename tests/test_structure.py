"""Tests for the deterministic normal form (tools/structure.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.structure import forms, render, same_structure  # noqa: E402
from tools.target_set import same_glyph  # noqa: E402


def test_axis_associativity_is_ignored():
    assert same_structure("⿰木⿰日月", "⿲木日月")
    assert same_structure("⿰⿰木日月", "⿲木日月")
    assert same_structure("⿱木⿱日月", "⿳木日月")


def test_axis_mixing_is_not_associativity():
    """Only the same axis merges; horizontal and vertical never collapse."""
    assert not same_structure("⿰木⿰日月", "⿱木⿰日月")
    assert not same_structure("⿲木日月", "⿳木日月")


def test_operand_order_is_preserved():
    assert not same_structure("⿰木⿰日月", "⿰木⿰月日")
    assert not same_structure("⿰目木", "相")


def test_dictionary_expansion_bridges_granularity():
    """``在`` = ``⿸⿻#(P)一⿰#(S)土``, so a contracted spelling must match.

    This is the pair the bounded BFS in ``same_glyph`` rejected below cap 4096.
    """
    assert same_structure("⿰在乎", "⿰⿸⿻#(P)一⿰#(S)土⿱#(P)⿻#(Sg)䒑")
    assert same_glyph("⿰在乎", "⿰⿸⿻#(P)一⿰#(S)土⿱#(P)⿻#(Sg)䒑")


def test_symmetric():
    a, b = "⿱一土", "王"
    assert same_structure(a, b) == same_structure(b, a) is True


def test_unparseable_is_not_equal():
    assert same_structure("###", "木") is False


def test_forms_are_bounded_and_renderable():
    f = forms("⿰在乎")
    assert f and all(isinstance(render(x), str) for x in f)
