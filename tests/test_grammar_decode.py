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
    """Unary operators exist: ⿾/⿿ mirror a single operand.  The table is copied
    from the parser rather than hard-coded, because a stale copy made the
    automaton reject 95 gold labels that use them."""
    assert all(v in (1, 2, 3) for v in IDC_ARITY.values())
    assert {v for v in IDC_ARITY.values()} == {1, 2, 3}


def test_stroke_chain_bracket_is_a_leaf():
    """`#(丨b一-丨)` tokenizes to `[`, primitives, `-`, `]` and is one leaf.

    The group must therefore claim a parent slot when it closes; otherwise every
    label whose last component is a stroke chain ends with "stack not empty".
    """
    st, g = feed(["⿰", "木", "[", "#(S)", "#(H)", "-", "#(S)", "]"])
    assert st is not None and g.complete(*st)


def test_stroke_chain_bracket_cannot_overfill_a_node():
    assert feed(["⿰", "[", "#(S)", "]", "[", "#(S)", "]", "木"])[0] is None


def test_stroke_chain_bracket_needs_a_parent_slot():
    """A complete tree has no slot left, so a stroke chain cannot follow it."""
    st, g = feed(["木"])
    assert g.complete(*st)
    assert feed(["木", "[", "#(S)", "]"])[0] is None


def test_modifier_param_still_consumes_no_slot():
    """`[1:]` is a single parameter token, not a node: it may sandwich a leaf."""
    st, g = feed(["⿰", "[1:2]", "木", "[1:2]", "对"])
    assert st is not None and g.complete(*st)


def test_punctuation_inside_primitives_is_not_a_node():
    """`-` occurs inside `#(一-𠃍𠄌)` and `[1:]` but is not an IDS node.

    Classifying every non-IDC token as a leaf let the decoder emit `⿱-⿰…`,
    which the parser rejects -- so "grammar-constrained" output was not always
    parseable.  The alphabet must be defined by what the parser accepts.
    """
    tokens = ["<BOS>", "<EOS>", "<PAD>", "<UNK>", "⿰", "木", "[", "]", "[1:]", "-"]
    id2 = {i: t for i, t in enumerate(tokens)}
    g = IdsGrammar(id2, 1)
    dash = tokens.index("-")
    one = tokens.index("1:") if "1:" in tokens else None
    assert not bool(g.is_leaf[dash])
    assert not bool(g.is_idc[dash])
    assert bool(g.is_leaf[tokens.index("木")])
    assert one is None


def test_bracket_interior_admits_no_operators():
    """Operators inside `[...]` diverge; primitives, dashes and params are legal.

    The tokenizer writes a stroke chain such as `#(-丿𠃌)` as
    ``['[', '-', '#(P)', '#(HSg)', ']']``, so the interior must accept primitives
    and the dash separator.  Restricting it to complete parameters alone rejected
    93 of 400 gold labels.  Operators remain banned there: allowing them let the
    decoder build `[#(S)#(SH)⿹一口[#(S)]…` and run to max_len without closing.
    """
    tokens = ["<BOS>", "<EOS>", "<PAD>", "<UNK>", "⿰", "木", "[", "]", "[1:]", "-", "#(P)"]
    id2 = {i: t for i, t in enumerate(tokens)}
    g = IdsGrammar(id2, 1)
    mask = g.mask_table("cpu")[g.mask_type([1], 1)]
    assert bool(mask[tokens.index("[1:]")]), "complete parameters are legal inside"
    assert bool(mask[tokens.index("]")]), "the bracket must be closable"
    assert bool(mask[tokens.index("-")]), "the dash separator is legal inside"
    assert bool(mask[tokens.index("#(P)")]), "stroke primitives are legal inside"
    assert not bool(mask[tokens.index("⿰")]), "operators must not nest in a bracket"
    assert not bool(mask[tokens.index("<EOS>")]), "cannot end inside a bracket"


def test_mask_table_has_three_rows_cached_per_device():
    tokens = ["<BOS>", "<EOS>", "<PAD>", "<UNK>", "⿰", "木", "[1:]"]
    id2 = {i: t for i, t in enumerate(tokens)}
    g = IdsGrammar(id2, 1)
    t1 = g.mask_table("cpu")
    t2 = g.mask_table("cpu")
    assert t1 is t2
    assert t1.shape == (3, len(tokens))


def test_transition_is_memoised_but_unchanged():
    """The cache must not be observable: same input, same state, list or tuple.

    ``advance`` is called once per hypothesis per step, so it is memoised; the
    state had to become a tuple for that.  A caller may still pass a list.
    """
    g = IdsGrammar(ID2, EOS)
    stack, depth = g.start(), 0
    assert isinstance(stack, tuple)
    first = g.advance(stack, depth, TID["\u2ff0"])
    assert g.advance(stack, depth, TID["\u2ff0"]) == first
    assert g.advance([1], 0, TID["\u2ff0"]) == first
    assert first is not None and first[0] == (0, 2)


def test_mask_type_is_a_pure_function_of_the_state():
    g = IdsGrammar(ID2, EOS)
    assert g.mask_type(g.start(), 0) == 2      # mid node: still expecting a child
    assert g.mask_type((), 0) == 1             # complete tree
    assert g.mask_type((1,), 1) == 0           # inside a bracket group
    assert g.mask_type([1], 1) == 0
