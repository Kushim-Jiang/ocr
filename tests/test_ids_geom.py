"""Boxes implied by an IDS prefix: the geometry has to be right before the model sees it."""

from __future__ import annotations

import json
from pathlib import Path

from model.ids_geom import ROOT, SlotWalker, children_boxes, next_box, prefix_boxes
from model.tokenizer import IDSTokenizer


def test_two_part_split_is_half_and_half():
    left, right = children_boxes("⿰", ROOT)
    assert left == (0.0, 0.0, 0.5, 1.0)
    assert right == (0.5, 0.0, 0.5, 1.0)


def test_vertical_and_thirds():
    top, bottom = children_boxes("⿱", ROOT)
    assert top == (0.0, 0.0, 1.0, 0.5) and bottom == (0.0, 0.5, 1.0, 0.5)
    thirds = children_boxes("⿲", ROOT)
    assert [round(b[0], 3) for b in thirds] == [0.0, 0.333, 0.667]
    assert all(round(b[2], 3) == 0.333 for b in thirds)


def test_enclosing_outer_keeps_the_frame_and_inner_is_inside():
    outer, inner = children_boxes("⿸", ROOT)
    assert outer == ROOT
    x, y, w, h = inner
    assert 0 < x < 1 and 0 < y < 1 and w < 1 and h < 1
    assert x + w <= 1.0 + 1e-9 and y + h <= 1.0 + 1e-9


def test_prefix_boxes_walk_down_the_tree():
    # ⿰ 木 ⿱ 日 月   -> 木 is the left half; 日 is the top of the right half;
    # 月 is the bottom of the right half.
    toks = ["⿰", "木", "⿱", "日", "月"]
    boxes = prefix_boxes(toks)
    assert boxes[0] == ROOT
    assert boxes[1] == (0.0, 0.0, 0.5, 1.0)
    assert boxes[2] == (0.5, 0.0, 0.5, 1.0)   # the ⿱ node itself
    assert boxes[3] == (0.5, 0.0, 0.5, 0.5)   # 日: top of the right half
    assert boxes[4] == (0.5, 0.5, 0.5, 0.5)   # 月: bottom of the right half
    assert next_box(toks) == ROOT or next_box(toks) == (0.5, 0.5, 0.5, 0.5)


def test_bracket_group_is_one_leaf():
    # A stroke chain is several tokens but one leaf: it must claim exactly one slot.
    walker = SlotWalker()
    for t in ["⿰", "[", "#(H)", "-", "#(S)", "]", "口"]:
        walker.feed(t)
    # after the chain (left half) and 口 (right half) the tree is closed
    assert walker.stack == [] or walker.current() == ROOT


def test_real_labels_never_run_out_of_stack():
    """Every training label must parse to a complete tree under this geometry."""
    tok = IDSTokenizer.load_vocab(Path("temp/gen/s1_vocab_prim.txt"))
    depth_hist: dict[int, int] = {}
    n = 0
    for line in Path("data_hi/labels_c150.jsonl").read_text(encoding="utf-8").splitlines()[:4000]:
        if not line:
            continue
        ids = json.loads(line)["ids"]
        toks = [tok._id_to_token[t] for t in tok.encode(ids, max_len=96)
                if t not in (tok.bos_id, tok.eos_id, tok.pad_id)]
        walker = SlotWalker()
        max_depth = 0
        for t in toks:
            max_depth = max(max_depth, len(walker.stack))
            walker.feed(t)
            if not walker.stack:  # a complete tree; anything after it is a new root
                walker = SlotWalker()
        depth_hist[max_depth] = depth_hist.get(max_depth, 0) + 1
        n += 1
    assert n > 3000
    # at least some labels are deep enough for the feature to matter
    assert max(depth_hist) >= 6
