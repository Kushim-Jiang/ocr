"""Tests for the IDS equivalence class (tools/target_set.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import parse_node
from tools.target_set import _bracketings, bracket_variants, render, target_set

# Real DB forms: 树 = ⿰木d对, 对 = ⿰又d寸, 权 = ⿰木d又.
SHU = "⿰木d对"


def test_contains_itself():
    for s in [SHU, "⿰又d寸", "⿲木又d寸", "#(H)"]:
        assert s in target_set(s, 32)


def test_contraction_is_in_class():
    """⿰权寸 uses 权 = ⿰木d又., i.e. it *contracts* a subtree into a char."""
    ts = set(target_set(SHU, 64))
    assert "⿰权寸" in ts


def test_flat_ternary_is_in_class():
    """Expanding both operands inside a ternary bracket must land in the class."""
    ts = set(target_set(SHU, 64))
    assert "⿲木又d寸" in ts or "⿲木d又d寸" in ts


def test_operand_order_is_never_permuted():
    ts = set(target_set(SHU, 64))
    for bad in ["⿰对木d", "⿰对d木", "⿰寸权", "⿲又d木寸"]:
        assert bad not in ts, bad


def test_no_self_reference():
    """The class must not contain the character itself as a shortcut."""
    assert "树" not in set(target_set(SHU, 64))


def test_class_is_connected_both_ways():
    a = set(target_set(SHU, 64))
    b = set(target_set("⿰权寸", 64))
    assert "⿰权寸" in a
    assert SHU in b or "⿰木对" in b


def test_bracketings_binary_to_ternary_and_back():
    got = _bracketings(["木", "又", "寸"], "⿰", 64)
    assert "⿲木又寸" in got
    assert "⿰木⿰又寸" in got
    assert "⿰⿰木又寸" in got


def test_bracketings_preserve_order():
    got = _bracketings(["a", "b", "c"], "⿰", 64)
    assert all(v.replace("⿰", "").replace("⿲", "") in ("abc",) for v in got), got


def test_bracket_variants_keeps_render():
    node = parse_node("⿰木又")
    assert render(node) in bracket_variants(node, 64)


def test_primitive_passthrough():
    assert target_set("#(H)", 16) == ("#(H)",)


def test_unparseable_is_singleton():
    assert target_set("###", 16) == ("###",)


def test_shorter_forms_come_first():
    ts = target_set(SHU, 64)
    assert ts[0] == min(ts, key=len)
