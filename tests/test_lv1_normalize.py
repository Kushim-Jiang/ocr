from idsparser.normalize_expression import normalise_expression


def test_top_over_enclosure_rebrackets_to_component():
    """⿱十⿵冂并 and ⿵⿱十冂并 describe the same glyph."""
    assert normalise_expression("⿱十⿵冂并") == "⿵𲓜并"
    assert normalise_expression("⿵⿱十冂并") == "⿵𲓜并"


def test_already_canonical_is_idempotent():
    assert normalise_expression("⿵𲓜并") == "⿵𲓜并"
    assert normalise_expression("⿵𲓜羊") == "⿵𲓜羊"


def test_top_over_enclosure_with_other_bottom():
    assert normalise_expression("⿱十⿵冂羊") == "⿵𲓜羊"
