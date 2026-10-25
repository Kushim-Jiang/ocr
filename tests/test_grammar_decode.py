"""Tests for the IDS grammar automaton used by constrained decoding."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.grammar_decode import IDC_ARITY, IdsGrammar

TOKENS = [
    "<BOS>", "<EOS>", "<PAD>", "<UNK>",
    "⿰", "⿱", "⿲", "⿳", "⿻",
    "木", "对", "又", "寸", "一", "#(H)", "#(S)",
    "[", "]", "[1:2]", "-",
]
ID2 = {i: t for i, t in enumerate(TOKENS)}
TID = {t: i for i, t in ID2.items()}
EOS = TID["<EOS>"]


def feed(seq: list[str]):
    g = IdsGrammar(ID2, EOS)
    stack, depth = g.start(), 0
    for t in seq:
        st = g.advance(stack, depth, TID[t])
        if st is None:
            return None, g
        stack, depth = st
    return (stack, depth), g


def test_tree_bracket_tree_is_complete():
    st, g = feed(["⿰", "木", "对"])
    assert st is not None and g.complete(*st)


def test_ternary_complete():
    st, g = feed(["⿲", "木", "又", "寸"])
    assert st is not None and g.complete(*st)


def test_nested_complete():
    st, g = feed(["⿰", "木", "⿰", "又", "寸"])
    assert st is not None and g.complete(*st)


def test_missing_operand_is_incomplete():
    st, g = feed(["⿰", "木"])
    assert st is not None and not g.complete(*st)


def test_extra_operand_is_rejected():
    """⿰ consumes exactly two children; a third token has no slot."""
    assert feed(["⿰", "木", "对", "又"])[0] is None


def test_operator_without_children_is_illegal_at_root_end():
    st, g = feed(["⿰"])
    assert st is not None and not g.complete(*st)


def test_leading_leaf_cannot_take_a_second_node():
    assert feed(["木", "对"])[0] is None


def test_bracket_param_is_opaque():
    st, g = feed(["⿰", "[1:2]", "木", "对"])
    assert st is not None and g.complete(*st)


def test_br_close_without_open_is_illegal():
    assert feed(["⿰", "木", "]"])[0] is None


def test_eos_only_allowed_on_complete_tree():
    g = IdsGrammar(ID2, EOS)
    done = feed(["⿰", "木", "对"])[0]
    partial = feed(["⿰", "木"])[0]
    m_done = g.mask(done[0], done[1], "cpu")
    m_part = g.mask(partial[0], partial[1], "cpu")
    assert bool(m_done[EOS]) is True
    assert bool(m_part[EOS]) is False


def test_no_idc_allowed_after_complete_tree():
    g = IdsGrammar(ID2, EOS)
    done = feed(["⿰", "木", "对"])[0]
    m = g.mask(done[0], done[1], "cpu")
    for op in IDC_ARITY:
        if op in TID:
            assert bool(m[TID[op]]) is False
    assert bool(m[TID["木"]]) is False


def test_every_idc_has_arity():
    assert all(v in (2, 3) for v in IDC_ARITY.values())
