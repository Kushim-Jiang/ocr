"""
Recursive stroke-based IDS layout engine.

Walks the IDS tree bottom-up:
- Leaf characters: rendered at full 200×200 grid via kage-engine
- Composite nodes: children positioned based on operator using their
  natural bounding boxes — NO stretching, NO 99-references,
  NO aspect-ratio tricks.  Every stroke has an absolute coordinate.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, ".")

GAP = 6  # px between components
MARGIN = 12  # px around the entire composition

# ── Lazy kage-engine singleton ────────────────────────────────────────
_ENGINE: "Any" = None  # kage.Kage instance, lazy-imported


def _engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    import csv

    try:
        from kage import Kage
        from kage.components import Components
        from kage.font.sans import Sans
    except ImportError:
        _KP = str(Path(__file__).resolve().parent.parent / "temp" / "kage-engine-dev")
        if _KP not in sys.path:
            sys.path.insert(0, _KP)
        from kage import Kage
        from kage.components import Components
        from kage.font.sans import Sans

    comp = Components(ignore_version=True)
    dump = Path(__file__).resolve().parent.parent / "temp/dump/dump_newest_only.txt"
    with open(dump, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="|"):
            try:
                name, data = row[0].strip(), row[2].strip()
                if name and data:
                    comp.push(name, data)
            except IndexError:
                pass

    eng = Kage(ignore_component_version=True)
    eng.font = Sans()
    eng.components = comp
    _ENGINE = eng
    return eng


# ── Low-level helpers ─────────────────────────────────────────────────


def _render(ref: str) -> list[list[float]] | None:
    """Render *ref* at full 200×200 grid → list of [type, f1, f2, x1, y1, …]."""
    eng = _engine()
    kage = f"99:0:0:0:0:200:200:{ref}"
    try:
        strokes = eng.get_each_strokes(kage)
        result = []
        for s in strokes:
            pts = []
            for v in (s.vec_1, s.vec_2, s.vec_3, s.vec_4):
                if not (math.isnan(v.x) or math.isnan(v.y)):
                    pts.append(v.x)
                    pts.append(v.y)
                else:
                    break
            if pts:
                result.append([float(s.a1_100), float(s.a2_100), float(s.a3_100)] + pts)
        return result
    except Exception:
        return None


def _bbox(strokes: list[list[Any]]) -> tuple[float, float, float, float]:
    """(min_x, min_y, max_x, max_y) of strokes."""
    xs, ys = [], []
    for s in strokes:
        for i in range(3, len(s), 2):
            xs.append(s[i])
            ys.append(s[i + 1])
    if xs:
        return (min(xs), min(ys), max(xs), max(ys))
    return (0, 0, 200, 200)


def _translate(strokes: list[list[float]], dx: float, dy: float) -> list[list[float]]:
    """Shift each stroke by (dx, dy)."""
    result = []
    for s in strokes:
        ns = s[:3]
        for i in range(3, len(s)):
            ns.append(s[i] + (dx if i % 2 == 1 else dy))
        result.append(ns)
    return result


# ── Learned variant data (from GlyphWiki dump analysis) ─────────────
_VARIANT_DATA: dict[str, dict[str, str]] = {}
_vd_path = Path(__file__).resolve().parent.parent / "temp" / "variant_data.json"
if _vd_path.exists():
    import json

    _raw = json.loads(_vd_path.read_text(encoding="utf-8")).get("best_variant", {})
    for char, entries in _raw.items():
        _VARIANT_DATA[char] = {k: v for k, v in entries}


def _select_variant(char: str, op: str, pos: int) -> str:
    """Pick the best GlyphWiki variant for *char* at *position* under *op*."""
    eng = _engine()
    cp = ord(char)
    if not (0x4E00 <= cp <= 0x9FFF):
        return char
    base = f"u{cp:04x}"
    pos_key = f"U+{ord(op):04X}:{pos}"

    # 1. Learned variant data (most reliable)
    if char in _VARIANT_DATA and pos_key in _VARIANT_DATA[char]:
        cand = _VARIANT_DATA[char][pos_key]
        if "@" in cand:
            cand = cand.split("@")[0]
        if eng.components.search(cand):
            return cand

    # 2. Position-specific patterns
    if pos == 0:
        cand = f"{base}-01"
        if eng.components.search(cand):
            return cand
    elif pos == 1 and ord(op) in (0x2FF0, 0x2FF2):
        cand = f"{base}-02"
        if eng.components.search(cand):
            return cand

    # 3. Base name (resolves through 99-refs)
    return base


# ── Recursive layout ──────────────────────────────────────────────────


def _layout(node, parent_op: str | None = None, parent_pos: int = 0):
    """Recursively layout *node* → (flat_strokes, bbox).

    *parent_op* / *parent_pos* tell a leaf what position variant to use.
    """
    from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive

    # ── Leaf ──────────────────────────────────────────────────────
    if isinstance(node, IDSLeaf):
        ref = _select_variant(node.char, parent_op or "⿰", parent_pos)
        strokes = _render(ref)
        if strokes is None:
            strokes = _render(f"u{ord(node.char):04x}")
        if strokes is None:
            strokes = [[0.0, 0.0, 0.0, 0.0, 0.0, 200.0, 200.0]]
        return strokes, _bbox(strokes)

    if isinstance(node, IDSPrimitive):
        s: list[list[float]] = [[0.0, 0.0, 0.0, 0.0, 0.0, 200.0, 200.0]]
        return s, (0.0, 0.0, 200.0, 200.0)

    if not isinstance(node, IDSComposite):
        return [], (0, 0, 0, 0)

    op = node.operator
    cp = ord(op)

    # ── Recurse into children with position info ──────────────────
    child_data: list[tuple[list[list[float]], tuple]] = []
    for pos, child in enumerate(node.children):
        cd = _layout(child, op, pos)
        child_data.append(cd)

    # ── 2-child horizontal ⿰ ──────────────────────────────────────
    if cp == 0x2FF0 and len(child_data) == 2:
        s0, b0 = child_data[0]
        s1, b1 = child_data[1]
        w0, w1 = b0[2] - b0[0], b1[2] - b1[0]

        # Scale X only — keep Y natural
        total_w = w0 + w1
        avail_w = 200 - 2 * MARGIN - GAP
        scale_x = avail_w / total_w if total_w > 0 else 1.0

        ox0 = MARGIN - b0[0] * scale_x
        ox1 = MARGIN + w0 * scale_x + GAP - b1[0] * scale_x

        # Y unchanged (sy=1.0), then center full composition vertically
        placed0 = [_scale_translate(st, scale_x, ox0, 0.0, 1.0) for st in s0]
        placed1 = [_scale_translate(st, scale_x, ox1, 0.0, 1.0) for st in s1]
        combined = placed0 + placed1

        # Center the full bbox vertically
        _, mny, _, mxy = _bbox(combined)
        comp_h = mxy - mny
        y_shift = (200 - comp_h) / 2 - mny
        if abs(y_shift) > 0.5:
            combined = [_translate_one(st, 0.0, y_shift) for st in combined]

        return combined, _bbox(combined)

    # ── 2-child vertical ⿱ ────────────────────────────────────────
    if cp == 0x2FF1 and len(child_data) == 2:
        s0, b0 = child_data[0]
        s1, b1 = child_data[1]
        h0, h1 = b0[3] - b0[1], b1[3] - b1[1]

        # Scale Y only — keep X natural
        total_h = h0 + h1
        avail_h = 200 - 2 * MARGIN - GAP
        scale_y = avail_h / total_h if total_h > 0 else 1.0

        oy0 = MARGIN - b0[1] * scale_y
        oy1 = MARGIN + h0 * scale_y + GAP - b1[1] * scale_y

        # X unchanged, then center full composition horizontally
        placed0 = [_scale_translate(st, 1.0, 0.0, oy0, scale_y) for st in s0]
        placed1 = [_scale_translate(st, 1.0, 0.0, oy1, scale_y) for st in s1]
        combined = placed0 + placed1

        # Center the full bbox horizontally
        mnx, _, mxx, _ = _bbox(combined)
        comp_w = mxx - mnx
        x_shift = (200 - comp_w) / 2 - mnx
        if abs(x_shift) > 0.5:
            combined = [_translate_one(st, x_shift, 0.0) for st in combined]

        return combined, _bbox(combined)

    # ── 3-child horizontal ⿲ / vertical ⿳ ─────────────────────────
    if cp in (0x2FF2, 0x2FF3) and len(child_data) == 3:
        return _layout_n(op, child_data)

    # ── Enclosures ────────────────────────────────────────────────
    if cp in (0x2FF8, 0x2FF9, 0x2FFA, 0x2FF4, 0x2FF5, 0x2FF6, 0x2FF7) and len(child_data) == 2:
        return _layout_enclosure(op, child_data)

    # ── Fallback ──────────────────────────────────────────────────
    all_strokes = []
    for s, _ in child_data:
        all_strokes.extend(s)
    return all_strokes, _bbox(all_strokes)


def _scale_translate(
    s: list[float],
    sx: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
    sy: float | None = None,
) -> list[float]:
    """Scale (x by *sx*, y by *sy* or *sx*), then translate by (*tx*, *ty*)."""
    if sy is None:
        sy = sx
    ns = s[:3]
    for i in range(3, len(s)):
        if i % 2 == 1:
            ns.append(s[i] * sx + tx)
        else:
            ns.append(s[i] * sy + ty)
    return ns


def _translate_one(s: list[float], dx: float, dy: float) -> list[float]:
    """Translate a single stroke by (dx, dy)."""
    ns = s[:3]
    for i in range(3, len(s)):
        ns.append(s[i] + (dx if i % 2 == 1 else dy))
    return ns


def _layout_n(op: str, child_data: list) -> tuple[list[list[float]], tuple]:
    """Ternary operators — axis-specific scaling."""
    is_h = ord(op) in (0x2FF2, 0x2FFC)
    total_dim = 0.0
    child_dims = []
    for cd in child_data:
        _, b = cd
        d = (b[2] - b[0]) if is_h else (b[3] - b[1])
        total_dim += d
        child_dims.append(d)

    avail = 200 - 2 * MARGIN - 2 * GAP
    scale = avail / total_dim if total_dim > 0 else 1.0
    results = []
    offset = MARGIN
    for i, (s, b) in enumerate(child_data):
        d = child_dims[i]
        if is_h:
            ox = offset - b[0] * scale
            results.extend([_scale_translate(st, scale, ox, 0.0, 1.0) for st in s])
        else:
            oy = offset - b[1] * scale
            results.extend([_scale_translate(st, 1.0, 0.0, oy, scale) for st in s])
        offset += d * scale + GAP

    combined = results
    # Center composition
    mnx, mny, mxx, mxy = _bbox(combined)
    if is_h:
        shift = (200 - (mxy - mny)) / 2 - mny
        if abs(shift) > 0.5:
            combined = [_translate_one(st, 0.0, shift) for st in combined]
    else:
        shift = (200 - (mxx - mnx)) / 2 - mnx
        if abs(shift) > 0.5:
            combined = [_translate_one(st, shift, 0.0) for st in combined]

    return combined, _bbox(combined)


def _layout_enclosure(op: str, child_data: list) -> tuple[list[list[float]], tuple]:
    """Basic enclosure: wall child on outside, inside child centred."""
    cp = ord(op)
    s_wall, b_wall = child_data[0]
    s_in, b_in = child_data[1]

    # Use learned wall size or defaults
    wall_props = {
        0x2FF8: (0.35, 0.35),  # ⿸ upper-left
        0x2FF9: (0.35, 0.35),  # ⿹ upper-right
        0x2FFA: (0.35, 0.35),  # ⿺ lower-left
        0x2FF4: (1.0, 1.0),  # ⿴ full
        0x2FF5: (1.0, 0.15),  # ⿵ above
        0x2FF6: (1.0, 0.15),  # ⿶ below
        0x2FF7: (0.15, 1.0),  # ⿷ left
    }
    pw, ph = wall_props.get(cp, (0.5, 0.5))
    margin = 0.08

    # Position wall at full box
    placed: list[list[float]] = []
    placed.extend(_translate(s_wall, MARGIN - b_wall[0], MARGIN - b_wall[1]))

    # Position inside centred in remaining space
    ox = MARGIN + (200 - 2 * MARGIN) * pw * margin - b_in[0]
    oy = MARGIN + (200 - 2 * MARGIN) * ph * margin - b_in[1]
    placed.extend(_translate(s_in, ox, oy))

    return placed, _bbox(placed)


# ── Public API ────────────────────────────────────────────────────────


def flatten_ids(ids_str: str) -> str:
    """Convert an IDS string to flat Kage stroke data (matches zi.tools).

    Uses axis-specific scaling:
    - ⿰: scale X only, keep Y natural → center vertically
    - ⿱: scale Y only, keep X natural → center horizontally
    - Every stroke has an absolute coordinate, no 99-references.
    """
    from idsparser.parser import parse_node

    try:
        node = parse_node(ids_str)
    except Exception:
        return ""

    strokes, _ = _layout(node)

    parts = []
    for s in strokes:
        parts.append(":".join(f"{v:.0f}" for v in s))
    return "$".join(parts)


def _stroke_count(char: str) -> int:
    """Approximate stroke count from IDS decomposition."""
    from idsparser.normalize_lv1 import _STROKES
    from idsparser.parser import _node_to_tree_str

    try:
        db = _get_db()
        resolved = db.resolve(f"{char}*")
        if not resolved:
            resolved = db.resolve(f"{char}.")
        if not resolved:
            return 1
        best = min(resolved, key=lambda t: len(_node_to_tree_str(t)))
        s = _node_to_tree_str(best)
        total = 0
        i = 0
        while i < len(s):
            if s[i] == "#":
                j = s.index(")", i) + 1
                param = s[i + 2 : j - 1]
                if all(ord(c) < 128 for c in param):
                    total += 1
                else:
                    for seg in param.split("-"):
                        if seg:
                            total += sum(1 for c in seg if c in _STROKES)
                i = j
            else:
                i += 1
        return max(1, total)
    except Exception:
        return 1


_db_instance = None


def _get_db():
    global _db_instance
    if _db_instance is None:
        from idsparser import load_ids

        _db_instance = load_ids("ids/ids_lv0.txt")
    return _db_instance
