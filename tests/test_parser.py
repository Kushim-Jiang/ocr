"""Unit tests for idsparser."""

from __future__ import annotations

from pathlib import Path

import pytest

from idsparser import (
    IDSBracket,
    IDSComposite,
    IDSDB,
    IDSExpr,
    IDSLeaf,
    IDSNode,
    IDSParseError,
    IDSPrimitive,
    IDSRef,
    get_ids,
    load_ids,
    load_ids_str,
)

# ── Fixtures ───────────────────────────────────────────────────────────────

IDS_LV0 = Path(__file__).resolve().parent.parent / "ids" / "ids_lv0.txt"


@pytest.fixture(scope="session")
def db() -> IDSDB:
    return load_ids(IDS_LV0)


# ── Small inline samples for parser unit tests ────────────────────────────

SIMPLE_IDS = """\
一\t#(H)(.);{一}#(T)(t)
亣\t⿱丶.丌(.);⿱丶s丌(J)
井\t⿻廾.一.
三\t⿱一.二.\t⿱二.一.
丈\t⿻𠂇.乀.(.);⿻𠂇.乀t(K);⿻𠂇.丶.(d)
东\t⿻[1:]亅⿱⿻𠃊.一.八d
"""

SINGLE_LINE = "一\t#(H)(.);{一}#(T)(t)\n"

NO_IDS = "foo\tbar\n"


# ══════════════════════════════════════════════════════════════════════════
# Parser unit tests — inline data, no file I/O
# ══════════════════════════════════════════════════════════════════════════


class TestLoadIdsStr:
    def test_simple_load(self):
        db = load_ids_str(SIMPLE_IDS)
        assert len(db) == 10  # 一:2 + 亣:2 + 井:1 + 三:1 + 丈:3 + 东:1

    def test_empty_text(self):
        db = load_ids_str("")
        assert len(db) == 0

    def test_comment_only(self):
        db = load_ids_str("# comment\n# another")
        assert len(db) == 0

    def test_missing_tab(self):
        db = load_ids_str("abc")
        assert len(db) == 0


class TestGetIds:
    def test_get_specific(self):
        db = load_ids_str(SIMPLE_IDS)
        result = get_ids(db, "亣.")
        assert "亣." in result
        assert len(result["亣."]) == 1
        assert str(result["亣."][0]) == "⿱丶.丌*"

    def test_get_all_variants(self):
        db = load_ids_str(SIMPLE_IDS)
        result = get_ids(db, "亣")
        assert set(result.keys()) == {"亣.", "亣J"}

    def test_get_nonexistent(self):
        db = load_ids_str(SIMPLE_IDS)
        assert get_ids(db, "不存在") == {}

    def test_get_base_form(self):
        db = load_ids_str(SIMPLE_IDS)
        result = get_ids(db, "井*")
        assert "井*" in result
        assert str(result["井*"][0]) == "⿻廾.一."

    def test_multi_expr(self):
        db = load_ids_str(SIMPLE_IDS)
        result = get_ids(db, "丈K")
        assert "丈K" in result
        assert str(result["丈K"][0]) == "⿻𠂇.乀t"


class TestAstNodes:
    def test_leaf_str(self):
        leaf = IDSLeaf("一", "")
        assert str(leaf) == "一*"
        leaf2 = IDSLeaf("一", ".")
        assert str(leaf2) == "一."

    def test_composite_str(self):
        c = IDSComposite("⿱", (IDSLeaf("一", "."), IDSLeaf("二", ".")))
        assert str(c) == "⿱一.二."

    def test_primitive_str(self):
        p = IDSPrimitive("H")
        assert str(p) == "#(H)"

    def test_ref_str(self):
        r = IDSRef("一")
        assert str(r) == "{一}"

    def test_bracket_str(self):
        b = IDSBracket("1:")
        assert str(b) == "[1:]"

    def test_expr_str(self):
        e = IDSExpr(IDSComposite("⿻", (IDSLeaf("廾", "."), IDSLeaf("一", "."))))
        assert str(e) == "⿻廾.一."

    def test_expr_to_full(self):
        e = IDSExpr(
            IDSPrimitive("T"),
            suffix="t",
            context="一",
        )
        assert e.to_full() == "{一}#(T)(t)"
        assert str(e) == "#(T)"

    def test_nodes_are_hashable(self) -> None:
        s: set[IDSLeaf | IDSComposite | IDSExpr] = {
            IDSLeaf("一", "."),
            IDSLeaf("二", "."),
            IDSComposite("⿱", (IDSLeaf("一", "."), IDSLeaf("二", "."))),
            IDSExpr(IDSComposite("⿱", (IDSLeaf("一", "."), IDSLeaf("二", ".")))),
        }
        assert len(s) == 4


class TestParserEdgeCases:
    """Various edge-cases in the grammar."""

    def test_dot_suffix(self):
        """Ensure '.' is treated as a suffix, not a structural char."""
        db = load_ids_str("亣\t⿱丶.丌(.)\n")
        expr = get_ids(db, "亣.")["亣."][0]
        # The leaf 丶 has suffix '.', and 丌 has no suffix (→ *)
        assert str(expr) == "⿱丶.丌*"

    def test_bracket_param(self):
        db = load_ids_str(SIMPLE_IDS)
        expr = get_ids(db, "东*")["东*"][0]
        root = expr.node
        assert isinstance(root, IDSComposite)
        # Bracket [1:] is now stored as bracket_param on the composite
        assert root.bracket_param == "1:"
        # ⿻ has exactly 2 children (亅 and the inner composite)
        assert len(root.children) == 2
        assert isinstance(root.children[0], IDSLeaf)

    def test_curly_context(self):
        db = load_ids_str(SINGLE_LINE)
        expr = get_ids(db, "一t")["一t"][0]
        assert expr.context == "一"
        assert isinstance(expr.node, IDSPrimitive)

    def test_multi_tab(self):
        """Tab-separated alternative expressions."""
        db = load_ids_str("三\t⿱一.二.\t⿱二.一.\n")
        result = get_ids(db, "三*")
        assert len(result["三*"]) == 2

    def test_semicolon_separated(self):
        """Semicolon separates variants within one column."""
        db = load_ids_str(SINGLE_LINE)
        result = get_ids(db, "一")
        assert "一." in result
        assert "一t" in result

    def test_parse_error_line_number(self):
        """Parser error should report the correct line."""
        bad = "一\t⿱一.二.\n坏\tinvalid(\n"
        with pytest.raises(IDSParseError) as exc:
            load_ids_str(bad)
        assert "Line 2" in str(exc.value)


class TestResolve:
    def test_resolve_leaf(self):
        db = load_ids_str("一\t#(H)(.)\n")
        trees = db.resolve("一.")
        assert len(trees) == 1
        assert isinstance(trees[0], IDSPrimitive)

    def test_resolve_composite(self, db: IDSDB):
        trees = db.resolve("亣.")
        assert len(trees) >= 1
        assert all(isinstance(t, IDSNode) for t in trees)

    def test_reverse_lookup_simple(self, db: IDSDB):
        assert db.reverse_lookup("⿰禾口") == "和"

    def test_reverse_lookup_with_node(self, db: IDSDB):
        from idsparser.parser import parse_node

        node = parse_node("⿰禾口")
        assert db.reverse_lookup(node) == "和"

    def test_reverse_lookup_not_found(self):
        db = load_ids_str("一\t#(H)(.)\n和\t⿰禾口(.)\n")
        assert db.reverse_lookup("⿰禾禾") is None

    def test_reverse_lookup_all_simple(self):
        db = load_ids_str("一\t#(H)(.)\n和\t⿰禾口(.)\n")
        assert db.reverse_lookup_all("⿰禾口") == ["和"]

    def test_reverse_lookup_all_multi(self):
        db = load_ids_str("㖈\t⿱老口(.)\n䎛\t⿱老口\n")
        assert db.reverse_lookup_all("⿱老口") == ["㖈", "䎛"]

    def test_reverse_lookup_all_includes_context(self):
        db = load_ids_str("和\t{禾}⿰禾口(.)\n")
        assert db.reverse_lookup_all("⿰禾口") == ["和"]

    def test_reverse_lookup_primitive(self):
        db = load_ids_str("一\t#(H)(.)\n")
        assert db.reverse_lookup("#(H)") == "一"

    def test_resolve_nonexistent(self):
        db = load_ids_str("")
        assert db.resolve("不存在") == []

    def test_resolve_compound(self):
        db = load_ids_str(SIMPLE_IDS)
        trees = db.resolve("井*")
        assert len(trees) >= 1
        # 井* = ⿻廾.一.
        # 廾. → IDS lookup, 一. → #(H)
        result_str = str(trees[0])
        assert "#(H)" in result_str

    def test_resolve_cycle_detection(self):
        """Circular reference should not cause infinite recursion."""
        cyclic = "甲\t⿰甲乙.(.)\n乙\t⿰甲乙.(.)\n"
        db = load_ids_str(cyclic)
        trees = db.resolve("甲.")
        # Should terminate and return at least one tree
        assert len(trees) >= 1

    def test_resolve_max_depth(self):
        db = load_ids_str(SIMPLE_IDS)
        trees = db.resolve("亣.", max_depth=1)
        assert len(trees) >= 1


# ══════════════════════════════════════════════════════════════════════════
# Integration tests — require the actual ids_lv0.txt file
# ══════════════════════════════════════════════════════════════════════════


class TestIntegration:
    """These tests require the ids_lv0.txt data file."""

    @pytest.fixture(autouse=True)
    def check_data(self):
        if not IDS_LV0.exists():
            pytest.skip(f"{IDS_LV0} not found")

    def test_load_full_db(self, db: IDSDB) -> None:
        assert len(db) > 100_000

    def test_known_char(self, db: IDSDB) -> None:
        result = get_ids(db, "一")
        assert "一." in result
        assert "一t" in result
        assert str(result["一."][0]) == "#(H)"

    def test_multiple_variants(self, db: IDSDB) -> None:
        result = get_ids(db, "丈")
        assert len(result) == 3  # 丈., 丈K, 丈d

    def test_specific_variant(self, db: IDSDB) -> None:
        result = get_ids(db, "丈K")
        assert "丈K" in result

    def test_resolve_full(self, db: IDSDB) -> None:
        # 亣. → fully resolved to primitives
        trees = db.resolve("亣.")
        assert len(trees) >= 1
        resolved = str(trees[0])
        # Should contain only primitive nodes (#) and operators
        assert "#" in resolved
        assert "亣" not in resolved  # no unresolved chars

    def test_resolve_all_variants(self, db: IDSDB) -> None:
        result = db.resolve_all("亣")
        assert "亣." in result
        assert "亣J" in result

    def test_complex_tree(self, db: IDSDB) -> None:
        """东 contains bracket params and complex nesting."""
        result = get_ids(db, "东*")
        assert "东*" in result
        expr = result["东*"][0]
        assert "[1:]" in str(expr)


# ══════════════════════════════════════════════════════════════════════════
# Regression tests — known parse outputs
# ══════════════════════════════════════════════════════════════════════════


class TestRegression:
    def test_cjk_extension_g(self):
        """Characters from Extension G (𰀀-𱍊) must be recognised as CJK."""
        db = load_ids_str("𰀀\t#(D)\n")
        result = get_ids(db, "𰀀*")
        assert "𰀀*" in result

    def test_cjk_extension_h(self):
        """Characters from Extension H (𱍋-𲎰) must be recognised."""
        db = load_ids_str("𲎰\t#(D)\n")
        result = get_ids(db, "𲎰*")
        assert "𲎰*" in result

    def test_katakana(self):
        """Katakana ユ, コ are used in decompositions."""
        db = load_ids_str("丑\t⿼ユ.十.(.)\n")
        result = get_ids(db, "丑.")
        assert "丑." in result

    def test_unary_operator(self):
        """⿾ and ⿿ are unary operators (no crash)."""
        db = load_ids_str("𠄏\t⿿了.\n")
        result = get_ids(db, "𠄏*")
        assert "𠄏*" in result
        root = result["𠄏*"][0].node
        assert isinstance(root, IDSComposite)
        assert root.operator == "⿿"
        assert len(root.children) == 1


# ══════════════════════════════════════════════════════════════════════════
# Similarity tests (lv0-level)
# ══════════════════════════════════════════════════════════════════════════


class TestSimilarity:
    def test_self_similarity(self, db: IDSDB):
        from idsparser.parser import ids_similarity

        assert ids_similarity(db, "和", "和") == 1.0

    def test_identical_decomposition(self):
        from idsparser.parser import ids_similarity

        db = load_ids_str("㖈\t⿱老口(.)\n䎛\t⿱老口\n")
        assert ids_similarity(db, "㖈", "䎛") == 1.0

    def test_jaccard_half(self):
        from idsparser.parser import ids_similarity

        db = load_ids_str("和\t⿰禾口\n味\t⿰口未\n")
        # 和: {⿰, 禾, 口}, 味: {⿰, 口, 未}
        # intersection: {⿰, 口}, union: {⿰, 禾, 口, 未}
        assert abs(ids_similarity(db, "和", "味") - 0.5) < 1e-9

    def test_no_common(self):
        from idsparser.parser import ids_similarity

        db = load_ids_str("一\t#(H)\n二\t⿱一一\n")
        assert ids_similarity(db, "一", "二") == 0.0

    def test_no_decomposition(self):
        from idsparser.parser import ids_similarity

        db = load_ids_str("和\t⿰禾口\n")
        assert ids_similarity(db, "和", "不存在") == 0.0

    def test_most_similar_identical(self, db: IDSDB):
        from idsparser.parser import most_similar

        result = most_similar(db, "和", top_n=1)
        assert len(result) >= 1
        top_char, top_score = result[0]
        assert top_score > 0.5

    def test_lv0_signature(self):
        from idsparser.parser import lv0_signature

        db = load_ids_str("和\t⿰禾口\n")
        sig = lv0_signature(db, "和")
        assert "⿰" in sig
        assert "禾" in sig
        assert "口" in sig
        assert len(sig) == 3


class TestResolveSimilarity:
    def test_self_similarity(self, db: IDSDB):
        from idsparser.parser import resolve_similarity

        assert resolve_similarity(db, "一", "一") == 1.0

    def test_h_t_similar(self):
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        # 冫 = ⿱#(D)#(T), contains T — find a char with H
        db = load_ids_str("甲\t#(H)\n乙\t#(T)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    def test_d_n_similar(self):
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t#(D)\n乙\t#(N)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    def test_s_sg_similar(self):
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t#(S)\n乙\t#(Sg)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    def test_identical_resolved_tree(self, db: IDSDB):
        from idsparser.parser import resolve_similarity

        # 一 resolves to #(H)
        assert resolve_similarity(db, "一", "一") == 1.0

    def test_partial_structure(self):
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿻#(S)#(H)\n乙\t⿻#(S)#(H)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    def test_different_operator(self):
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿰#(S)#(H)\n乙\t⿱#(S)#(H)\n")
        # Same children but different operator, not in any group → 0
        assert resolve_similarity(db, "甲", "乙") == 0.0

    # ── Operator equivalence groups ────────────────────────────────────

    def test_op_group_lr_enc_left(self):
        """⿰AB ≃ ⿷AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿰#(H)#(S)\n乙\t⿷#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_lr_sur_ul(self):
        """⿰AB ≃ ⿸AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿰#(H)#(S)\n乙\t⿸#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_lr_sur_ll(self):
        """⿰AB ≃ ⿺AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿰#(H)#(S)\n乙\t⿺#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_lr_wrap_rev(self):
        """⿰AB ≃ ⿼BA (reversed children)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿰#(H)#(S)\n乙\t⿼#(S)#(H)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_lr_wrap2_rev(self):
        """⿰AB ≃ ⿽BA (reversed children)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿰#(H)#(S)\n乙\t⿽#(S)#(H)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_tb_sur_top(self):
        """⿱AB ≃ ⿵AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿱#(H)#(S)\n乙\t⿵#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_tb_sur_bot(self):
        """⿱AB ≃ ⿶AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿱#(H)#(S)\n乙\t⿶#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_tb_sur_ur(self):
        """⿱AB ≃ ⿹AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿱#(H)#(S)\n乙\t⿹#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_tb_wrap_rev(self):
        """⿱AB ≃ ⿽BA (reversed children)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿱#(H)#(S)\n乙\t⿽#(S)#(H)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_full_sur_top(self):
        """⿴AB ≃ ⿵AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿴#(H)#(S)\n乙\t⿵#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_full_sur_bot(self):
        """⿴AB ≃ ⿶AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿴#(H)#(S)\n乙\t⿶#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_full_sur_left(self):
        """⿴AB ≃ ⿷AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿴#(H)#(S)\n乙\t⿷#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    def test_op_group_full_wrap(self):
        """⿴AB ≃ ⿼AB (same children, 0.95)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿴#(H)#(S)\n乙\t⿼#(H)#(S)\n")
        assert abs(resolve_similarity(db, "甲", "乙") - 0.95) < 1e-9

    # ── Same-operator rebracketing ─────────────────────────────────────

    def test_same_op_rebracket_ci0(self):
        """⿻(⿻(H,S), P) = ⿻(H, ⿻(S,P))."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿻⿻#(H)#(S)#(P)\n" "乙\t⿻#(H)⿻#(S)#(P)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    def test_same_op_rebracket_ci1(self):
        """⿻(P, ⿻(H,S)) = ⿻(⿻(P,H), S)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿻#(P)⿻#(H)#(S)\n" "乙\t⿻⿻#(P)#(H)#(S)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    # ── Cross-operator (LINEAR × ENCLOSURE) rebracketing ──────────────

    def test_cross_op_linear_enclosure(self):
        """⿰(H, ⿸(S,P)) = ⿸(⿰(H,S), P)."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿰#(H)⿸#(S)#(P)\n" "乙\t⿸⿰#(H)#(S)#(P)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    def test_cross_op_enclosure_linear(self):
        """⿸(⿰(H,S), P) = ⿰(H, ⿸(S,P))."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿸⿰#(H)#(S)#(P)\n" "乙\t⿰#(H)⿸#(S)#(P)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    # ── Ternary → binary ──────────────────────────────────────────────

    def test_ternary_lr_to_binary(self):
        """⿲HSP = ⿰H⿰SP."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿲#(H)#(S)#(P)\n" "乙\t⿰#(H)⿰#(S)#(P)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0

    def test_ternary_tb_to_binary(self):
        """⿳HSP = ⿱H⿱SP."""
        from idsparser import load_ids_str
        from idsparser.parser import resolve_similarity

        db = load_ids_str("甲\t⿳#(H)#(S)#(P)\n" "乙\t⿱#(H)⿱#(S)#(P)\n")
        assert resolve_similarity(db, "甲", "乙") == 1.0
