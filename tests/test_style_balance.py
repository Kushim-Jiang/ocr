"""Style re-balancing must compute the mix it promises, and stay bounded.

Ext J is 22.5% `V` + 20.5% `B` renders while the training corpus is 5.3% + 1.3%,
and the model is 10-15 points worse on exactly those families -- on seen
characters too (`temp/style_diag.py`). The fix is importance weights on the
sampler, which is only safe if the weights are computed from the real files and
clipped: an unclipped weight on `B` is 15x, and this project has already lost a
run to catastrophic forgetting on a narrow subset.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.train_gen import style_shares, style_tag, style_weights, weighted_shares


def _rows(*names: str) -> list[dict]:
    return [{"file": n, "ids": "⿰木又"} for n in names]


def test_style_tag_reads_the_render_suffix() -> None:
    assert style_tag("U+4E2D_G.png") == "G"
    assert style_tag("涓€_V.png") == "V"
    assert style_tag("no_suffix_in_name.png") == "name"


def test_absent_style_is_floored_not_dropped() -> None:
    train = _rows("a_G.png", "b_G.png", "c_J.png")
    hold = _rows("x_G.png")
    weights = style_weights(train, hold, lo=0.3, hi=4.0)
    # G is the only style in the holdout, J appears nowhere in it.
    assert weights[0] > 1.0
    assert weights[2] == 0.3


def test_rare_style_is_capped() -> None:
    train = _rows(*["a_G.png"] * 99, "b_B.png")
    hold = _rows(*["x_B.png"] * 30, *["y_G.png"] * 70)
    weights = style_weights(train, hold, lo=0.3, hi=4.0)
    assert weights[-1] == 4.0  # 0.30/0.01 = 30x, capped


def test_sampler_mix_moves_toward_the_holdout() -> None:
    train = _rows(*["a_G.png"] * 90, *["b_B.png"] * 10)
    hold = _rows(*["x_G.png"] * 30, *["y_B.png"] * 70)
    weights = style_weights(train, hold, lo=0.3, hi=4.0)
    per_style = {style_tag(r["file"]): w for r, w in zip(train, weights)}
    got = weighted_shares(style_shares(train), per_style)
    assert got["B"] > style_shares(train)["B"]
    assert got["B"] <= style_shares(hold)["B"] + 1e-9


def test_shares_sum_to_one() -> None:
    rows = _rows("a_G.png", "b_H.png", "c_H.png")
    shares = style_shares(rows)
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    assert shares["H"] == 2 / 3
