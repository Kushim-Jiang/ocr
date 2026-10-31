"""Component-crop augmentation: operand splitting and crop geometry."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.train_gen import (
    CROP_OPS,
    crop_operand,
    expand_crop_rows,
    split_top_operands,
)


class TestSplitTopOperands:
    @pytest.mark.parametrize(
        "ids,op,parts",
        [
            ("⿰口木", "⿰", ["口", "木"]),
            ("⿱一#(Sg)", "⿱", ["一", "#(Sg)"]),
            ("⿰一⿰#(P)#(HSg)", "⿰", ["一", "⿰#(P)#(HSg)"]),
            ("⿲一二三", "⿲", ["一", "二", "三"]),
            ("⿳一二三", "⿳", ["一", "二", "三"]),
            # Nested operator on the left operand, atoms on the right.
            ("⿱⿰口木一", "⿱", ["⿰口木", "一"]),
            # Operators may carry a bracket parameter; it belongs to the operator,
            # not to a separate symbol.
            ("⿰⿱#(P)#(S)⿻[1:]#(S)弓", "⿰", ["⿱#(P)#(S)", "⿻[1:]#(S)弓"]),
            ("⿰⿱#(P)#(S)⿻[l,b]#(HSHP)人", "⿰", ["⿱#(P)#(S)", "⿻[l,b]#(HSHP)人"]),
        ],
    )
    def test_clean_operators_split(self, ids, op, parts):
        assert split_top_operands(ids) == (op, parts)

    @pytest.mark.parametrize(
        "ids",
        [
            "#(H)",              # a single stroke chain, no operator
            "口",
            "⿸广木",             # enclosing operator: boxes cannot be cut cleanly
            "⿺乙一",
            "⿰口",               # too few operands
            "⿰口木木",           # trailing junk after the operands
            "",
        ],
    )
    def test_rejects_what_it_cannot_cut(self, ids):
        assert split_top_operands(ids) is None

    def test_only_geometric_operators_are_eligible(self):
        assert set(CROP_OPS) == {"⿰", "⿱", "⿲", "⿳"}


def _glyph(size=64) -> Image.Image:
    """White square with a black bar on the left half and a dot on the right."""
    img = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, size // 2 - 2, size - 8], fill=0)
    d.rectangle([size - 20, size // 2 - 4, size - 10, size // 2 + 4], fill=0)
    return img


class TestCropOperand:
    def test_left_operand_keeps_only_the_left_half(self):
        img = _glyph()
        left = crop_operand(img, "⿰", 0)
        right = crop_operand(img, "⿰", 1)
        # The left half is one solid block; the right half is one small dot.
        assert ImageOps_ink(left) > 4 * ImageOps_ink(right)

    def test_output_is_square_so_the_resize_does_not_stretch(self):
        for op, idx in [("⿰", 0), ("⿰", 1), ("⿱", 0), ("⿲", 2), ("⿳", 1)]:
            out = crop_operand(_glyph(), op, idx)
            assert out.size[0] == out.size[1]

    def test_component_is_upscaled_to_fill_its_frame(self):
        img = _glyph(64)
        # Crop tightly to the ink first; the operand crop must then be as large as
        # its own tight box, not a fixed fraction of the original.
        tight = img.crop(ImageOps_invert(img).getbbox())
        left = crop_operand(img, "⿰", 0)
        assert max(left.size) >= max(tight.size) // 2

    def test_blank_image_is_returned_unchanged(self):
        blank = Image.new("L", (32, 32), 255)
        assert crop_operand(blank, "⿰", 0) is blank


def ImageOps_invert(img: Image.Image) -> Image.Image:
    from PIL import ImageOps

    return ImageOps.invert(img)


def ImageOps_ink(img: Image.Image) -> int:
    return sum(img.histogram()[:128])


class _FakeTok:
    """Just enough tokenizer for expand_crop_rows: everything but a known UNK encodes."""

    def __init__(self, unk_tokens: set[str] | None = None):
        self._token_to_id = {"<UNK>": 0}
        self.unk_tokens = unk_tokens or set()

    def encode(self, s: str, max_len: int = 96) -> list[int]:
        return [0] if s in self.unk_tokens else [1]


class TestExpandCropRows:
    def test_zero_probability_changes_nothing(self):
        rows = [{"file": "a.png", "ids": "⿰口木"}]
        assert expand_crop_rows(rows, _FakeTok(), 96, 0.0) is rows

    def test_whole_glyph_rows_are_always_kept(self):
        rows = [{"file": f"{i}.png", "ids": "⿰口木"} for i in range(50)]
        out = expand_crop_rows(rows, _FakeTok(), 96, 1.0)
        assert all(r in out for r in rows)

    def test_crop_rows_carry_the_operand_as_their_label(self):
        rows = [{"file": "a.png", "ids": "⿰口木"}]
        out = expand_crop_rows(rows, _FakeTok(), 96, 1.0)
        assert len(out) == 2
        crop = out[1]
        assert crop["ids"] in {"口", "木"}
        assert crop["crop"][0] == "⿰"
        assert crop["file"] == "a.png"

    def test_uncuttable_labels_contribute_no_crop(self):
        rows = [{"file": "a.png", "ids": "⿸广木"}, {"file": "b.png", "ids": "#(H)"}]
        assert expand_crop_rows(rows, _FakeTok(), 96, 1.0) == rows

    def test_operand_outside_the_vocabulary_is_skipped(self):
        rows = [{"file": "a.png", "ids": "⿰口木"}]
        tok = _FakeTok(unk_tokens={"口", "木"})
        assert expand_crop_rows(rows, tok, 96, 1.0) == rows

    def test_probability_bounds_the_number_of_crops(self):
        rows = [{"file": f"{i}.png", "ids": "⿰口木"} for i in range(400)]
        out = expand_crop_rows(rows, _FakeTok(), 96, 0.25)
        added = len(out) - len(rows)
        assert 60 <= added <= 140
