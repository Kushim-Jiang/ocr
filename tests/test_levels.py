"""Tests for the reference-anchored level converter (idsparser/levels.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.levels import IDSLevels  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IDS_DIR = ROOT / "ids"


@pytest.fixture(scope="module")
def levels() -> IDSLevels:
    if not (IDS_DIR / "ids_lv0.txt").exists():
        pytest.skip("ids submodule is not checked out")
    return IDSLevels(IDS_DIR)


def _lines(level: int) -> list[str]:
    return (IDS_DIR / f"ids_lv{level}.txt").read_text("utf-8").splitlines()


# ── table integrity ────────────────────────────────────────────────────────


def test_levels_are_aligned(levels: IDSLevels) -> None:
    assert len(levels.characters) == 102_032
    for level in (0, 1, 2):
        assert tuple(levels._columns[level]) == levels.characters


def test_every_character_projects_exactly(levels: IDSLevels) -> None:
    for char in levels.characters:
        for source, target in ((0, 1), (1, 0), (1, 2), (2, 1)):
            assert levels.convert_char(char, source, target).columns == levels.entry(char, target)


def test_file_conversion_is_byte_exact(levels: IDSLevels) -> None:
    for source, target in ((0, 1), (1, 0), (1, 2), (2, 1)):
        text = "\n".join(_lines(source)) + "\n"
        assert levels.convert_text(text, source, target) == "\n".join(_lines(target)) + "\n"


def test_non_entry_lines_pass_through(levels: IDSLevels) -> None:
    text = "# comment\n\n樹\t⿰木尌\n"
    assert levels.convert_text(text, 0, 1).startswith("# comment\n\n樹\t")


# ── expression resolution ──────────────────────────────────────────────────


def test_every_reference_expression_resolves_to_its_character(levels: IDSLevels) -> None:
    for level in (0, 1, 2):
        for char in levels.characters:
            for col in levels.entry(char, level):
                for expr in col:
                    assert char in levels.lookup(expr, level)


def test_single_path_conversion_keeps_the_path(levels: IDSLevels) -> None:
    result = levels.convert_expression("⿰木d对", 0, 1)
    assert result.provenance == "expression"
    assert result.text == "⿰木对"


def test_re_decomposed_path_returns_every_target_path(levels: IDSLevels) -> None:
    """lv1 ``⿱斤一`` for 丘 has no lv0 counterpart; both lv0 paths are returned."""
    result = levels.convert_expression("⿱斤一", 1, 0)
    assert result.chars == ("丘",)
    assert result.text == "⿱⿸𠂆s丅一.(.);⿱⿸𠂆s丅一t(t)"


def test_ambiguous_expression_returns_all_candidates(levels: IDSLevels) -> None:
    assert levels.lookup("⿰亻具", 1) == ("俱", "倶")
    result = levels.convert_expression("⿰亻具", 1, 2)
    assert result.ambiguous
    assert set(result.chars) == {"俱", "倶"}


def test_primitive_is_not_mistaken_for_a_suffix(levels: IDSLevels) -> None:
    assert levels.convert_expression("#(S)", 0, 1).text == "#(S)"
    assert levels.convert_expression("#(-丿乀)", 0, 1).chars == ("人",)


def test_context_expression_is_preserved(levels: IDSLevels) -> None:
    result = levels.convert_expression("{一}#(T)(t)", 0, 1)
    assert result.text == "{一}#(T)(t)"
    assert result.chars == ("一",)


# ── structural fallback ────────────────────────────────────────────────────


def test_unknown_expression_keeps_its_tree(levels: IDSLevels) -> None:
    result = levels.convert_expression("⿰木⿱日大", 0, 2)
    assert result.provenance == "structural"
    assert result.text == "⿰木⿱日大"


def test_structural_fallback_applies_ucv(levels: IDSLevels) -> None:
    # UCV level 1 unifies the component ⿵戊天 with 烕 (entry 8a).
    result = levels.convert_expression("⿰木⿵戊天", 0, 1)
    assert result.provenance == "structural"
    assert result.text == "⿰木烕"


def test_unparseable_input_is_identity(levels: IDSLevels) -> None:
    # U+E000 is private-use: not an IDS leaf and not in the library.
    assert levels.convert_expression("\ue000", 0, 2).text == "\ue000"
    assert levels.convert_expression("\ue000", 0, 2).provenance == "identity"


def test_same_level_is_identity(levels: IDSLevels) -> None:
    result = levels.convert_expression("⿰木d对", 0, 0)
    assert result.provenance == "identity"
    assert result.text == "⿰木d对"
