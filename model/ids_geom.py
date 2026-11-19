"""Where in the frame does the token being written belong?

Every IDS string is also a *layout*: an operator splits its box, and a leaf fills
whatever box it inherits.  The decoder currently sees only the token sequence, so when
it is three levels deep it has no explicit idea that it is writing the lower-left
quarter of the glyph -- and the residual errors of the current model are exactly
structural (3.5%: wrong root operator, or the right leaves under the wrong bracketing).

This module turns a token prefix into the box the next token occupies, using the same
layout rule the renderers use (`tools/gen_compose.py`): half splits for ⿰/⿱, thirds for
⿲/⿳, full frame for the outer part of the enclosing operators and a lower-right box for
their inner part.  The real split ratios vary (0.34-0.66 for a two-part glyph), so these
are the *nominal* geometry; the point is the coarse "which region am I in", not the exact
cut.

The box is a pure function of the token prefix, which is what lets the same routine serve
training (teacher forcing over the gold prefix) and decoding (per-hypothesis, incrementally).
"""

from __future__ import annotations

from typing import Iterable

Box = tuple[float, float, float, float]  # x, y, w, h in [0, 1]

ROOT: Box = (0.0, 0.0, 1.0, 1.0)

# axis -> how the children tile the parent box
LAYOUT = {
    "⿰": ("h", 2),
    "⿱": ("v", 2),
    "⿲": ("h", 3),
    "⿳": ("v", 3),
    "⿸": ("surround", 2),
    "⿺": ("surround", 2),
    "⿴": ("enclosure", 2),
    "⿵": ("enclosure", 2),
    "⿶": ("enclosure", 2),
    "⿷": ("enclosure", 2),
    "⿹": ("enclosure", 2),
    "⿻": ("overlay", 2),
}

# inner part of an enclosing operator, as a fraction of the parent box
INNER = {
    "⿸": (0.38, 0.30, 0.52, 0.52),
    "⿺": (0.38, 0.16, 0.52, 0.52),
}


def children_boxes(op: str, box: Box) -> list[Box]:
    """The boxes of *op*'s children, in reading order."""
    x, y, w, h = box
    axis, n = LAYOUT.get(op, ("h", 2))
    if axis == "h":
        return [(x + w * k / n, y, w / n, h) for k in range(n)]
    if axis == "v":
        return [(x, y + h * k / n, w, h / n) for k in range(n)]
    if axis == "overlay":
        return [box, box]
    # enclosure: the outer component keeps the frame, the inner one sits inside it
    dx, dy, dw, dh = INNER.get(op, (0.25, 0.25, 0.5, 0.5))
    return [box, (x + w * dx, y + h * dy, w * dw, h * dh)]


class SlotWalker:
    """Incremental walker: feed tokens, ask for the box the next token occupies."""

    def __init__(self) -> None:
        # stack of (box, children_left); the top is the slot the next node fills
        self.stack: list[tuple[Box, int]] = [(ROOT, 1)]
        self.in_bracket = False

    def current(self) -> Box:
        return self.stack[-1][0] if self.stack else ROOT

    def feed(self, tok: str) -> None:
        """Consume one token (an operator, a leaf, or a bracket-group member)."""
        if tok == "[":
            self.in_bracket = True
            self._claim()  # the whole bracket group is one leaf
            return
        if tok == "]":
            self.in_bracket = False
            return
        if self.in_bracket:
            return  # primitives and separators inside a stroke chain
        if tok in LAYOUT:
            self._claim()
            for b in reversed(children_boxes(tok, self._last_box)):
                self.stack.append((b, 1))
            return
        self._claim()

    def _claim(self) -> None:
        """Take the current slot for the node that starts here."""
        if not self.stack:
            self._last_box = ROOT
            return
        box, _ = self.stack.pop()
        self._last_box = box

    def feed_many(self, toks: Iterable[str]) -> None:
        for t in toks:
            self.feed(t)


def prefix_boxes(tokens: list[str]) -> list[Box]:
    """``out[t]`` is the box that ``tokens[t]`` occupies (i.e. the slot before it)."""
    walker = SlotWalker()
    out: list[Box] = []
    for t in tokens:
        out.append(walker.current())
        walker.feed(t)
    return out


def next_box(tokens: list[str]) -> Box:
    """The box the token *after* this prefix would occupy."""
    walker = SlotWalker()
    walker.feed_many(tokens)
    return walker.current()
