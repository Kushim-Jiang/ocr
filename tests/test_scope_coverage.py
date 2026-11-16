"""Tests for the declared-scope coverage measurement (tools/scope_coverage.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.scope_coverage import analyse, char_leaves, flat, height, parse  # noqa: E402


def test_flat_scope_is_root_of_four_with_terminal_children():
    assert flat(parse("⿰氵二"))
    assert flat(parse("⿱艹田"))
    assert flat(parse("⿲木日月"))
    assert not flat(parse("⿱⿰土口#(S)"))     # nested
    assert not flat(parse("⿺辶木"))            # enclosure operator


def test_depth_counts_operator_levels():
    assert height(parse("#(H)")) == 0
    assert height(parse("⿰氵二")) == 1
    assert height(parse("⿱⿰土口#(S)")) == 2


def test_stroke_program_is_one_leaf_and_breaks_char_leaves():
    node = parse("⿰#(-丨㇌)木")
    assert node is not None
    assert height(node) == 1
    assert not char_leaves(node)              # the stroke program is not a character
    assert char_leaves(parse("⿰氵二"))


def test_bracket_parameter_stays_one_token():
    """`[...]` and `#(...)` are atomic; splitting them would break every label using them."""
    node = parse("⿰木[-#(S)#(HSg)]")
    assert node is not None
    assert height(node) == 1


def test_unparseable_label_is_reported_not_crashed():
    rows = [{"ids": "#(H)"}, {"ids": "⿰木"}, {"ids": ""}, {"ids": "⿰氵二"}]
    r = analyse(rows, [1, 2])
    assert r["rows"] == 4
    assert r["parseable"] == 2                 # only the primitive and the binary composite
    assert r["flat"] == 1
    assert r["depth1"] == 1                    # height 1 exactly: the binary composite
    assert r["by_depth"][1] == 2               # height <= 1 also admits the bare primitive
