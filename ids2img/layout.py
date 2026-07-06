"""
Clean layout engine — simple proportional splits with gaps.

Uses stroke-count-aware sizing for ⿰ and ⿱, and clean equal splits
for ternary operators.  Enclosure operators use a small amount of learned
data from GlyphWiki for the enclosure wall size.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from idsparser.parser import parse_node, IDSNode, IDSComposite, IDSLeaf, IDSPrimitive

_LAYOUT_STATS_PATH = Path(__file__).resolve().parent.parent / "temp" / "layout_stats.json"
_LAYOUT_STATS: dict[str, dict[str, dict]] = {}
if _LAYOUT_STATS_PATH.exists():
    _LAYOUT_STATS = json.loads(_LAYOUT_STATS_PATH.read_text(encoding="utf-8"))


@dataclass
class Frame:
    x: float = 0.0
    y: float = 0.0
    w: float = 200.0
    h: float = 200.0

    @classmethod
    def full(cls) -> Frame:
        return cls(0, 0, 200, 200)


GAP = 0.03  # small gap between components (6px in 200-grid)


def _child_frames(
    op: str,
    frame: Frame,
    n: int,
    sc: list[int] | None = None,
    bbox: list[tuple[float, float]] | None = None,
) -> list[Frame]:
    """Compute child frames with clean proportional splits.

    Parameters
    ----------
    bbox : list of (width, height), optional
        Natural bbox dimensions of each child component's variant.
        Used for proportioning instead of stroke counts when available.
        Width is used for ⿰ (horizontal), height for ⿱ (vertical).
    """
    X, Y, W, H = frame.x, frame.y, frame.w, frame.h
    cp = ord(op)

    # ── Handle 2-child operators ──
    if n == 2:
        if cp in (0x2FF0, 0x2FF1):  # ⿰ ⿱
            return _split_2(op, sc, bbox, X, Y, W, H)
        elif cp in (0x2FF8, 0x2FF9, 0x2FFA, 0x2FF4, 0x2FF5, 0x2FF6, 0x2FF7):
            return _enclosure(op, X, Y, W, H)
        elif cp in (0x2FFB, 0x2FFC, 0x2FFD):
            # Overlap / fill — equal halves
            return [Frame(X, Y, W / 2, H), Frame(X + W / 2, Y, W / 2, H)]

    # ── Handle 3-child operators ──
    if n == 3:
        return _split_3(op, X, Y, W, H)

    # Fallback: equal split
    return [Frame(X + i * W / n, Y, W / n, H) for i in range(n)]


def _split_2(
    op: str,
    sc: list[int] | None,
    bbox: list[tuple[float, float]] | None,
    X: float,
    Y: float,
    W: float,
    H: float,
) -> list[Frame]:
    """Two-component split: proportional or equal, with gap.

    Proportion is determined by (in priority order):
    1. Natural bbox dimensions (width for ⿰, height for ⿱)
    2. Stroke counts
    3. Equal (50/50) fallback
    """
    is_h = ord(op) == 0x2FF0  # ⿰ = horizontal

    # Prefer bbox-based proportions (matches zi.tools approach)
    r0 = r1 = 0.5
    if bbox is not None and len(bbox) >= 2:
        d0 = bbox[0][0] if is_h else bbox[0][1]  # width for ⿰, height for ⿱
        d1 = bbox[1][0] if is_h else bbox[1][1]
        if d0 > 0 and d1 > 0:
            total = d0 + d1
            r0 = d0 / total
            r1 = d1 / total
    elif sc and sc[0] > 0 and sc[1] > 0:
        total = sc[0] + sc[1]
        r0 = sc[0] / total
        r1 = sc[1] / total

    if is_h:
        w0 = (W - W * GAP) * r0
        w1 = (W - W * GAP) * r1
        return [
            Frame(X, Y, w0, H),
            Frame(X + w0 + W * GAP, Y, w1, H),
        ]
    else:
        h0 = (H - H * GAP) * r0
        h1 = (H - H * GAP) * r1
        return [
            Frame(X, Y, W, h0),
            Frame(X, Y + h0 + H * GAP, W, h1),
        ]


def _split_3(op: str, X: float, Y: float, W: float, H: float) -> list[Frame]:
    """Three-component split: equal thirds with gaps."""
    is_h = ord(op) in (0x2FF2, 0x2FFC)  # ⿲ horizontal
    gap_total = 2 * GAP

    if is_h:
        w = (1.0 - gap_total) / 3 * W
        gap_px = GAP * W
        return [
            Frame(X, Y, w, H),
            Frame(X + w + gap_px, Y, w, H),
            Frame(X + 2 * (w + gap_px), Y, w, H),
        ]
    else:
        h = (1.0 - gap_total) / 3 * H
        gap_px = GAP * H
        return [
            Frame(X, Y, W, h),
            Frame(X, Y + h + gap_px, W, h),
            Frame(X, Y + 2 * (h + gap_px), W, h),
        ]


def _enclosure(op: str, X: float, Y: float, W: float, H: float) -> list[Frame]:
    """Enclosure operators: wall + inside, using learned stats."""
    cp = ord(op)
    op_key = f"U+{cp:04X}"

    # Try learned wall size from GlyphWiki
    wall_w = 0.0
    wall_h = 0.0
    stats0 = _LAYOUT_STATS.get(op_key, {}).get("0")
    if stats0 and stats0["n"] >= 10:
        m = stats0["mean"]
        wall_w = m[2] - m[0]  # learned wall width fraction
        wall_h = m[3] - m[1]  # learned wall height fraction

    if cp == 0x2FF8:  # ⿸ upper-left enclosure
        if wall_w > 0 and wall_h > 0:
            return [
                Frame(X, Y, W * wall_w, H * wall_h),
                Frame(X + W * wall_w * 0.1, Y + H * wall_h * 0.1, W * (1.0 - wall_w * 0.1), H * (1.0 - wall_h * 0.1)),
            ]
        return [Frame(X, Y, W * 0.35, H * 0.35), Frame(X, Y, W, H)]

    elif cp == 0x2FF9:  # ⿹ upper-right
        if wall_w > 0 and wall_h > 0:
            return [
                Frame(X + W * (1 - wall_w), Y, W * wall_w, H * wall_h),
                Frame(X, Y, W * (1 - wall_w * 0.1), H * (1 - wall_h * 0.1)),
            ]
        return [Frame(X + W * 0.65, Y, W * 0.35, H * 0.35), Frame(X, Y, W, H)]

    elif cp == 0x2FFA:  # ⿺ lower-left
        if wall_w > 0 and wall_h > 0:
            return [
                Frame(X, Y + H * (1 - wall_h), W * wall_w, H * wall_h),
                Frame(X, Y, W, H * (1 - wall_h * 0.1)),
            ]
        return [Frame(X, Y + H * 0.65, W * 0.35, H * 0.35), Frame(X, Y, W, H)]

    elif cp == 0x2FF4:  # ⿴ full enclosure
        margin = 0.08
        return [
            Frame(X, Y, W, H),
            Frame(X + W * margin, Y + H * margin, W * (1 - 2 * margin), H * (1 - 2 * margin)),
        ]

    elif cp == 0x2FF5:  # ⿵ above
        if wall_h > 0:
            return [
                Frame(X, Y, W, H * wall_h),
                Frame(X, Y + H * wall_h, W, H * (1 - wall_h)),
            ]
        return [Frame(X, Y, W, H * 0.15), Frame(X, Y + H * 0.15, W, H * 0.85)]

    elif cp == 0x2FF6:  # ⿶ below
        if wall_h > 0:
            return [
                Frame(X, Y, W, H * (1 - wall_h)),
                Frame(X, Y + H * (1 - wall_h), W, H * wall_h),
            ]
        return [Frame(X, Y, W, H * 0.85), Frame(X, Y + H * 0.85, W, H * 0.15)]

    elif cp == 0x2FF7:  # ⿷ left
        if wall_w > 0:
            return [
                Frame(X, Y, W * wall_w, H),
                Frame(X + W * wall_w, Y, W * (1 - wall_w), H),
            ]
        return [Frame(X, Y, W * 0.15, H), Frame(X + W * 0.15, Y, W * 0.85, H)]

    return [Frame(X, Y, W, H), Frame(X, Y, W, H)]


def _collect_frames(
    node: IDSNode,
    frame: Frame,
    sc_map: dict[str, int],
    bbox_map: dict[str, tuple[float, float]] | None = None,
) -> list[dict]:
    if isinstance(node, IDSLeaf):
        return [{"part": node.char, "x": frame.x, "y": frame.y, "w": frame.w, "h": frame.h}]
    if isinstance(node, IDSPrimitive):
        return [{"part": f"#({node.params})", "x": frame.x, "y": frame.y, "w": frame.w, "h": frame.h}]
    if not isinstance(node, IDSComposite):
        return []

    children = node.children
    sc = [sc_map.get(c.char, 1) if isinstance(c, IDSLeaf) else 1 for c in children]
    bb = None
    if bbox_map is not None:
        bb = [bbox_map.get(c.char, (1, 1)) if isinstance(c, IDSLeaf) else (1, 1) for c in children]
    child_frames = _child_frames(node.operator, frame, len(children), sc, bb)

    result: list[dict] = []
    for child, cf in zip(children, child_frames):
        result.extend(_collect_frames(child, cf, sc_map, bbox_map))
    return result


def compute_frames(
    ids_str: str,
    stroke_counts: dict[str, int] | None = None,
    bbox_map: dict[str, tuple[float, float]] | None = None,
) -> list[dict]:
    """Compute per-component bounding boxes for an IDS string.

    Parameters
    ----------
    ids_str : str
        IDS string to decompose.
    stroke_counts : dict[str, int], optional
        Per-character stroke counts for proportional sizing.
    bbox_map : dict[str, (width, height)], optional
        Per-character natural bbox dimensions for better proportional
        sizing (matching zi.tools approach). Takes priority over
        stroke_counts.
    """
    node = parse_node(ids_str)
    return _collect_frames(node, Frame.full(), stroke_counts or {}, bbox_map)


def frames_to_kage_format(frames: list[dict]) -> str:
    parts: list[str] = []
    for f in frames:
        x2 = f["x"] + f["w"]
        y2 = f["y"] + f["h"]
        parts.append(f"99:0:0:{f['x']:.0f}:{f['y']:.0f}:{x2:.0f}:{y2:.0f}:{f['part']}")
    return "$".join(parts)
