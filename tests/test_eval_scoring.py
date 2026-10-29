"""The four verdicts in ``tools/eval_all.py`` must stay mutually consistent.

``either`` is the number the report quotes, so it has to be exactly the union of
``gly_raw`` and ``tok_raw`` -- not a fourth heuristic that drifts from the other
two. ``tok_raw`` exists because some labels have no reachable string: the
tokenizer rewrites primitive parameters, so ``decode(encode(gold)) != gold`` and
no model output can be glyph-equal to the stored label.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.tokenizer import IDSTokenizer
from tools.eval_all import score_sample

# A label whose primitive parameters the tokenizer rewrites on the way through,
# i.e. one of the 23% for which ``decode(encode(label)) != label``.
LOSSY = "⿺#(HPHwg)⿰⿻#(乛亅)#(T)乚"


def _tok(*labels: str) -> IDSTokenizer:
    return IDSTokenizer.from_labels(labels)


def test_identical_prediction_is_true_everywhere() -> None:
    tok = _tok("⿰木又")
    sc = score_sample("⿰木又", "⿰木又", tok, 96)
    assert all(sc.values())


def test_rebracketed_spelling_is_glyph_not_token() -> None:
    tok = _tok("⿰木⿰又寸")
    sc = score_sample("⿲木又寸", "⿰木⿰又寸", tok, 96)
    assert sc["gly_raw"] and not sc["tok_raw"] and sc["either"]


def test_round_trip_prediction_counts_only_by_token() -> None:
    tok = _tok(LOSSY)
    rt = tok.decode(tok.encode(LOSSY, max_len=96), strip_special=True)
    assert rt != LOSSY, "this label was chosen because the round trip is lossy"
    sc = score_sample(rt, LOSSY, tok, 96)
    assert sc["tok_raw"], "emitting the label's own tokens must count"
    assert not sc["gly_raw"], "the stored string is unreachable, so this cannot pass"
    assert sc["either"]


def test_either_is_exactly_the_union() -> None:
    tok = _tok("⿰木又", LOSSY)
    rt = tok.decode(tok.encode(LOSSY, max_len=96), strip_special=True)
    for pred, gold in [
        ("⿰木又", "⿰木又"),
        (rt, LOSSY),
        ("⿰木土", "⿰木又"),
        ("⿰又木", "⿰木又"),
    ]:
        sc = score_sample(pred, gold, tok, 96)
        assert sc["either"] == (sc["gly_raw"] or sc["tok_raw"] or sc["strict"])
