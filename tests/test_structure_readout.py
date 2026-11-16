"""Tests for the structure-readout protocol (tools/structure_readout.py)."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.structure_readout import EXCHANGE_OPS, exchange_halves, split_two  # noqa: E402


def test_split_two_returns_the_two_subtrees():
    assert split_two("⿰氵二") == ("⿰", "氵", "二")
    assert split_two("⿱⿰土口#(S)") == ("⿱", "⿰土口", "#(S)")


def test_split_two_rejects_what_it_cannot_exchange():
    assert split_two("#(H)") is None          # primitive, no halves
    assert split_two("⿲木日月") is None        # three blocks, not a pair
    assert split_two("⿰木") is None            # malformed


def test_exchanged_label_is_the_exchange():
    op, a, b = split_two("⿱⿰土口#(S)")
    assert op + b + a == "⿱#(S)⿰土口"


def _marked(op: str) -> tuple[Image.Image, Image.Image]:
    """A canvas whose first block is black and second block is grey."""
    im = Image.new("L", (64, 64), 255)
    draw = ImageDraw.Draw(im)
    if op == "⿰":
        draw.rectangle((0, 0, 31, 63), fill=0)
        draw.rectangle((32, 0, 63, 63), fill=128)
    else:
        draw.rectangle((0, 0, 63, 31), fill=0)
        draw.rectangle((0, 32, 63, 63), fill=128)
    return im, exchange_halves(im, op)


def test_exchange_moves_the_first_block_to_the_end():
    for op in EXCHANGE_OPS:
        im, out = _marked(op)
        assert im.getpixel((2, 2)) == 0 and im.getpixel((62, 62)) == 128
        # the dark block must now sit where the grey one was, and vice versa
        assert out.getpixel((2, 2)) == 128 and out.getpixel((62, 62)) == 0


def test_exchange_is_an_involution():
    for op in EXCHANGE_OPS:
        im, once = _marked(op)
        twice = exchange_halves(once, op)
        assert twice.tobytes() == im.tobytes()
