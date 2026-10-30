"""The per-style comparison must count each style's rows the way the report reads.

`tools/per_style_cmp.py` is what distinguishes "the reweighting worked" from "the
run trained longer", so its buckets have to be exactly the file suffixes and its
two verdicts have to be the project's two reference conventions.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer
from tools.per_style_cmp import per_style


def _tok() -> IDSTokenizer:
    return IDSTokenizer.from_labels(["⿰木又", "⿱木又"])


def test_groups_by_file_suffix() -> None:
    rows = [
        {"file": "a_G.png", "pred": "⿰木又", "gold": "⿰木又"},
        {"file": "b_G.png", "pred": "⿱木又", "gold": "⿰木又"},
        {"file": "c_V.png", "pred": "⿰木又", "gold": "⿰木又"},
    ]
    agg = per_style(rows, _tok())
    assert agg["G"] == [2, 1, 1]
    assert agg["V"] == [1, 1, 1]


def test_equivalent_spelling_counts_as_glyph_but_not_token() -> None:
    rows = [{"file": "a_V.png", "pred": "⿲木又寸", "gold": "⿰木⿰又寸"}]
    n, glyph, either = per_style(rows, _tok())["V"]
    assert (n, glyph, either) == (1, 1, 1)
