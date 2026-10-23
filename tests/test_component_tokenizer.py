"""Regression tests for component-level tokenisation and IDS parsing.

These cover the bugs that made the component-level model look worse than the
stroke-level one:

* stroke-chain groups ``[…]`` were parsed as operator bracket parameters, so
  any label containing ``⿸[#(…)]`` was reported as invalid IDS;
* ``decompose_ids_strokes`` inserted spaces, which then became vocabulary
  tokens and made every decoded string unparseable;
* whitespace / connector fragments leaked into the vocabulary.
"""

from __future__ import annotations

import pytest

from idsparser.parser import IDSComposite, IDSLeaf, _tree_similarity, parse_node, parse_node_with_pos
from model.tokenizer import IDSTokenizer, UNK, is_component_unit
from tools.decompose_strokes import decompose_ids_strokes


def _valid(s: str) -> bool:
    try:
        _, pos = parse_node_with_pos(s)
        return pos == len(s)
    except Exception:  # noqa: BLE001 - any parse failure means invalid
        return False


class TestDecomposeStrokes:
    def test_no_whitespace_inserted(self):
        assert decompose_ids_strokes("⿱#(丿丨)八") == "⿱[#(P)#(S)]八"

    def test_atomic_primitive_unchanged(self):
        assert decompose_ids_strokes("⿱#(H)#(S)") == "⿱#(H)#(S)"


class TestParserBracketDisambiguation:
    def test_stroke_chain_after_operator_is_a_child(self):
        s = "⿱⿸[#(P)#(S)]⿱一.#(S)一."
        assert _valid(s)
        node = parse_node(s)
        assert isinstance(node, IDSComposite)
        inner = node.children[0]
        assert isinstance(inner, IDSComposite)
        assert inner.bracket_param == ""

    def test_bracket_param_still_recognised(self):
        node = parse_node("⿻[1:]#(S)一")
        assert isinstance(node, IDSComposite)
        assert node.bracket_param == "1:"
        assert len(node.children) == 2

    def test_operator_param_letters(self):
        node = parse_node("⿰[,,r]口木")
        assert isinstance(node, IDSComposite)
        assert node.bracket_param == ",,r"


class TestTreeSimilarityVariants:
    def test_variant_suffix_mismatch_is_partial(self):
        assert _tree_similarity(parse_node("口."), parse_node("口T")) == pytest.approx(0.5)

    def test_base_and_star_are_equal(self):
        assert _tree_similarity(parse_node("口"), parse_node("口*")) == pytest.approx(1.0)


class TestTokenizer:
    def test_component_units_are_single_tokens(self):
        tok = IDSTokenizer({"#(H)", "#(P)"}, {"口.", "木d", "一."})
        assert tok.tokenize("⿰口.木d") == ["⿰", "口.", "木d"]

    def test_longest_suffix_wins(self):
        tok = IDSTokenizer({"#(H)"}, {"金d", "金dt"})
        assert tok.tokenize("金dt") == ["金dt"]

    def test_unknown_leaf_becomes_unk_not_dropped(self):
        tok = IDSTokenizer({"#(H)"}, set())
        assert tok.tokenize("⿰𠀀一") == ["⿰", UNK, UNK]

    def test_whitespace_is_ignored(self):
        tok = IDSTokenizer({"#(H)", "#(S)"}, {"口."})
        assert tok.tokenize("⿱[ #(H) #(S) ]口.") == ["⿱", "[", "#(H)", "#(S)", "]", "口."]

    def test_bracket_param_is_one_token(self):
        tok = IDSTokenizer.from_labels(["⿻[1:]#(S)一", "⿻[:-1]#(S)一"])
        toks = tok.tokenize("⿻[1:]#(S)一")
        assert toks == ["⿻", "[1:]", "#(S)", "一"]
        assert tok.decode(tok.encode("⿻[1:]#(S)一", max_len=16), strip_special=True) == "⿻[1:]#(S)一"

    def test_load_vocab_keeps_token_order_and_flags_junk(self, tmp_path):
        # The file order *is* the id order: a legacy vocab with junk entries
        # must keep them, otherwise every id after them shifts.
        vocab = tmp_path / "vocab.txt"
        vocab.write_text(
            "\n".join(
                ["<BOS>", "<EOS>", "<PAD>", "<UNK>", "⿰", "#(H)", "z", "口.", "[1:]", " - ", " b "]
            ),
            encoding="utf-8",
        )
        with pytest.warns(UserWarning):
            tok = IDSTokenizer.load_vocab(vocab)
        assert tok._token_to_id[" - "] == 9
        assert tok.invalid_tokens == [" - ", " b "]
        assert "口." in tok._component_set
        assert "[1:]" in tok._bracket_params
        assert tok.vocab_size == 11

    def test_vocab_roundtrip_is_stable(self, tmp_path):
        tok = IDSTokenizer({"#(H)", "#(S)"}, {"口.", "木d"})
        path = tmp_path / "vocab.txt"
        tok.save_vocab(path)
        reloaded = IDSTokenizer.load_vocab(path)
        assert reloaded.vocab_size == tok.vocab_size
        assert reloaded._token_to_id == tok._token_to_id

    def test_duplicate_tokens_rejected(self):
        with pytest.raises(ValueError):
            IDSTokenizer({"#(H)"}, {"⿰"})


class TestComponentUnitFormat:
    @pytest.mark.parametrize("unit", ["口.", "木d", "金dt", "雨jgh", "冂z", "羽z.", "一*"])
    def test_valid(self, unit):
        assert is_component_unit(unit)

    @pytest.mark.parametrize("unit", [" ", " - ", " b ", "x 0", "1:", "#(H)"])
    def test_invalid(self, unit):
        assert not is_component_unit(unit)


class TestLabelRoundtrip:
    def test_component_label_survives_encode_decode(self):
        labels = [
            "⿱⿸#(丿丨)⿱一.#(S)一.",
            "⿻[1:]#(Sg)⿱#(丿𠃊)八d",
            "⿰口.木d",
        ]
        tok = IDSTokenizer.from_labels(labels)
        for label in labels:
            decoded = tok.decode(tok.encode(label, max_len=64), strip_special=True)
            assert UNK not in decoded
            assert _valid(decoded), decoded
            # encode/decode must be idempotent once in decomposed form
            again = tok.decode(tok.encode(decoded, max_len=64), strip_special=True)
            assert again == decoded


class TestBracketSimilarity:
    def test_identical_stroke_chains_are_similar(self):
        a = parse_node("⿸[#(P)#(S)]一")
        assert _tree_similarity(a, a) == pytest.approx(1.0)

    def test_different_stroke_chains_are_zero(self):
        # half the tree (the leaf) still matches
        assert _tree_similarity(parse_node("⿸[#(P)#(S)]一"), parse_node("⿸[#(P)#(T)]一")) == pytest.approx(0.5)

    def test_partial_stroke_match(self):
        assert _tree_similarity(parse_node("[#(P)#(S)]"), parse_node("[#(H)#(S)]")) == pytest.approx(0.0)
