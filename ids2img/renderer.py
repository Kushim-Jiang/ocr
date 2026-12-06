"""
Renderer — connects idskage layout with kage-engine to produce images.

Also provides ``ZiToolsRenderer`` which uses the zi.tools API to render
any IDS string with professional-quality layout (no local layout engine
needed).

Usage::

    from ids2img.renderer import ZiToolsRenderer
    r = ZiToolsRenderer()
    img = r.render_ids("⿰日月", 128)
    img.save("output.png")
"""

from __future__ import annotations

import csv
import io
import json
import sys
import time
import urllib.request
import urllib.parse
import urllib.error
from pathlib import Path

import cairosvg

try:
    from kage import Kage
    from kage.components import Components
    from kage.font.sans import Sans
except ImportError:
    _KAGE_PATH = str(Path(__file__).resolve().parent.parent / "temp" / "kage-engine-dev")
    if _KAGE_PATH not in sys.path:
        sys.path.insert(0, _KAGE_PATH)
    try:
        from kage import Kage
        from kage.components import Components
        from kage.font.sans import Sans
    except ImportError:
        # kage-engine is an optional, untracked dependency (temp/ is gitignored).
        # Only KageRenderer needs it; layout/renderer tests must still run.
        Kage = None
        Components = None
        Sans = None


def _require_kage() -> None:
    if Kage is None:
        raise ImportError(
            "kage-engine is required for this renderer. Clone it into "
            "temp/kage-engine-dev (or pip install kage-engine)."
        )

import svgwrite
from PIL import Image

# ── Built-in minimal component database (fallback only) ───────────────

# fmt: off
_BUILTIN_COMPONENTS: dict[str, str] = {
    "日": "1:12:13:46:32:46:168"
         "$1:2:2:46:32:154:32"
         "$1:22:23:154:32:154:168"
         "$1:2:2:46:98:154:98"
         "$1:2:2:46:168:154:168",
    "艹": "1:0:0:13:39:187:39"
         "$1:0:0:72:13:72:64"
         "$1:0:0:128:13:128:64",
    "大": "1:0:0:38:44:160:44"
         "$2:0:7:100:16:83:68:14:104"
         "$2:7:0:112:44:140:78:180:98",
}
# fmt: on


def _load_glyphwiki(comp: Components, path: str | Path) -> None:
    """Load a GlyphWiki dump file into a ``Components`` instance."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        next(reader)  # skip header
        next(reader)
        for row in reader:
            name = row[0].strip() if len(row) > 0 else ""
            if not name:
                continue
            data = row[2].strip() if len(row) > 2 else ""
            comp.push(name, data)


def _collect_positions(node, result: list[tuple[str, int]]) -> None:
    """Walk an IDS tree and collect (operator, child_index) for each leaf.

    Fills *result* with one entry per leaf in tree order.
    """
    from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive

    if isinstance(node, IDSLeaf) or isinstance(node, IDSPrimitive):
        return
    if isinstance(node, IDSComposite):
        for pos, child in enumerate(node.children):
            result.append((node.operator, pos))
            _collect_positions(child, result)


# ── Rendering ──────────────────────────────────────────────────────────


class IDSRenderer:
    """Render IDS strings to 128×128 grayscale images via kage-engine.

    Parameters
    ----------
    glyphwiki_dump : str | Path, optional
        Path to a GlyphWiki ``dump_newest_only.txt`` file.  When provided,
        all glyphs from the dump are loaded, giving high-quality Bézier
        rendering for any CJK character.  When ``None``, a built-in
        mock database is used (仅几个 demo 字符, 质量差).
    font_cls : type, optional
        Kage font class (e.g. ``Sans``, ``Serif``).  Default: ``Sans``.
    """

    def __init__(
        self,
        glyphwiki_dump: str | Path | None = None,
        font_cls=None,
    ):
        _require_kage()
        self.engine = Kage(ignore_component_version=True)
        self.engine.font = (font_cls or Sans)()

        comp = Components(ignore_version=True)
        if glyphwiki_dump:
            _load_glyphwiki(comp, glyphwiki_dump)
        else:
            for name, data in _BUILTIN_COMPONENTS.items():
                comp.push(name, data)
            print(
                "Warning: IDSRenderer without GlyphWiki dump uses poor-quality "
                "mockdata (仅几个 demo 字符).  Pass glyphwiki_dump=... for "
                "real rendering."
            )
        self.engine.components = comp

        # Load variant selection data
        self._variant_data: dict[str, dict[str, str]] = {}
        vpath = Path(__file__).resolve().parent.parent / "temp" / "variant_data.json"
        if vpath.exists():
            import json

            vdata = json.loads(vpath.read_text(encoding="utf-8"))
            # Convert best_variant list-of-tuples to dict
            for char, entries in vdata.get("best_variant", {}).items():
                self._variant_data[char] = {k: v for k, v in entries}

    def _select_variant(self, char: str, op: str, position: int) -> str:
        """Select the best GlyphWiki variant for *char* at *position* under *op*.

        Uses real variant selection data from GlyphWiki dump.
        Falls back to base GlyphWiki name if no variant data exists.
        """
        cp = ord(char)
        if not (0x4E00 <= cp <= 0x9FFF):
            return char

        base_gwname = f"u{cp:04x}"
        pos_key = f"U+{ord(op):04X}:{position}"

        # Check variant data
        if char in self._variant_data and pos_key in self._variant_data[char]:
            variant = self._variant_data[char][pos_key]
            if self.engine.components.search(variant):
                return variant

        # Check common variant patterns
        if position == 0:
            candidate = f"{base_gwname}-01"
            if self.engine.components.search(candidate):
                return candidate
        elif position == 1 and ord(op) in (0x2FF0, 0x2FF2):
            candidate = f"{base_gwname}-02"
            if self.engine.components.search(candidate):
                return candidate

        # Fallback: base name
        if self.engine.components.search(base_gwname):
            return base_gwname
        return char

    def _get_natural_bbox(self, ref: str) -> tuple[float, float, float, float] | None:
        """Compute the natural stroke bounding box of a component variant.

        Returns (min_x, min_y, max_x, max_y) in the 200-grid, or None.
        """
        data = self.engine.components.search(ref)
        if not data:
            return None
        min_x = min_y = 999.0
        max_x = max_y = 0.0
        for stroke in data.split("$"):
            cols = stroke.split(":")
            if len(cols) < 7:
                continue
            for idx in (3, 5, 7, 9):
                if idx < len(cols):
                    try:
                        v = float(cols[idx])
                        min_x = min(min_x, v)
                        max_x = max(max_x, v)
                    except ValueError:
                        pass
            for idx in (4, 6, 8, 10):
                if idx < len(cols):
                    try:
                        v = float(cols[idx])
                        min_y = min(min_y, v)
                        max_y = max(max_y, v)
                    except ValueError:
                        pass
        if max_x > min_x and max_y > min_y:
            return (min_x, min_y, max_x, max_y)
        return None

    def _translate_frames(self, frames: list[dict], ids_str: str | None = None) -> str:
        """Build a Kage-format string from layout frames.

        Selects position-appropriate variants and adjusts each frame
        to preserve the component's natural aspect ratio.
        """
        op_positions: list[tuple[str, int]] = []
        if ids_str:
            from idsparser.parser import parse_node, IDSComposite

            try:
                node = parse_node(ids_str)
                if isinstance(node, IDSComposite):
                    _collect_positions(node, op_positions)
            except Exception:
                pass

        parts: list[str] = []
        for i, f in enumerate(frames):
            char = f["part"]
            x, y, w, h = f["x"], f["y"], f["w"], f["h"]

            # Select variant
            if i < len(op_positions):
                op, pos = op_positions[i]
                ref = self._select_variant(char, op, pos)
            else:
                cp = ord(char)
                ref = f"u{cp:04x}" if 0x4E00 <= cp <= 0x9FFF else char

            if not self.engine.components.search(ref):
                base = f"u{ord(char):04x}" if 0x4E00 <= ord(char) <= 0x9FFF else char
                ref = base if self.engine.components.search(base) else char

            # ── Aspect-ratio preservation ──
            # Adjust the bounding box so the component's natural aspect
            # ratio is preserved, centering it within the allocated space.
            bbox = self._get_natural_bbox(ref)
            if bbox:
                nw = bbox[2] - bbox[0]  # natural width
                nh = bbox[3] - bbox[1]  # natural height
                if nw > 0 and nh > 0:
                    box_aspect = w / h if h > 0 else 1.0
                    glyph_aspect = nw / nh
                    if glyph_aspect > 0:
                        if box_aspect > glyph_aspect:
                            # Box is wider than glyph → shrink horizontally
                            new_w = h * glyph_aspect
                            new_w = min(new_w, w)
                            x += (w - new_w) / 2
                            w = new_w
                        else:
                            # Box is taller than glyph → shrink vertically
                            new_h = w / glyph_aspect
                            new_h = min(new_h, h)
                            y += (h - new_h) / 2
                            h = new_h

            parts.append(f"99:0:0:{x:.0f}:{y:.0f}:{x+w:.0f}:{y+h:.0f}:{ref}")
        return "$".join(parts)

    def render_svg(self, kage_format_str: str) -> str:
        """Render a Kage-format string to SVG XML (white bg + black strokes)."""
        strokes = self.engine.get_each_strokes(kage_format_str)
        canvas = svgwrite.Drawing(size=("200", "200"))
        canvas.add(canvas.rect(insert=(0, 0), size=("100%", "100%"), fill="white"))
        self.engine.font.drawer(canvas, strokes)
        return canvas.tostring()

    def render_to_image(self, kage_format_str: str, image_size: int = 128) -> Image.Image:
        """Render a Kage-format string to a grayscale PIL image."""
        svg_xml = self.render_svg(kage_format_str)
        png_data = cairosvg.svg2png(
            bytestring=svg_xml.encode("utf-8"),
            output_width=image_size,
            output_height=image_size,
        )
        if png_data is None:
            return Image.new("L", (image_size, image_size), color=255)
        return Image.open(io.BytesIO(png_data)).convert("L")

    def render_ids(self, ids_str: str, image_size: int = 128) -> Image.Image:
        """Render an IDS string to a grayscale image using stroke-based layout."""
        from ids2img.flatten import flatten_ids

        kage_str = flatten_ids(ids_str)
        return self.render_to_image(kage_str, image_size)


class ZiToolsRenderer:
    """Render IDS strings via the zi.tools API.

    This bypasses our local layout engine entirely and uses the
    professional-grade layout from zi.tools.  Each unique IDS is
    fetched once and cached locally for subsequent re-use.

    Usage::

        r = ZiToolsRenderer()
        img = r.render_ids("⿰日月", 128)
        img.save("output.png")
    """

    API_BASE = "https://zi.tools/api/ids/zu"

    def __init__(self, cache_dir: str | Path | None = "temp/zi_cache"):
        self._cache_dir = Path(cache_dir) if cache_dir else None
        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_call = 0.0

    def _fetch(self, ids_str: str) -> dict:
        """Fetch kage+svg data for an IDS string (cached)."""
        # URL-safe encoding
        encoded = urllib.parse.quote(ids_str, safe="")
        cache_key = encoded

        # Check cache
        if self._cache_dir:
            cache_path = self._cache_dir / f"{cache_key}.json"
            if cache_path.exists():
                return json.loads(cache_path.read_text(encoding="utf-8"))

        # Rate limit: max 10 req/s
        elapsed = time.time() - self._last_call
        if elapsed < 0.1:
            time.sleep(0.1 - elapsed)

        url = f"{self.API_BASE}/{encoded}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ids-ocr/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"zi.tools API error for {ids_str!r}: {e}")

        self._last_call = time.time()

        # Cache
        if self._cache_dir:
            cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        return data

    def render_ids(self, ids_str: str, image_size: int = 128) -> Image.Image:
        """Render an IDS string to a grayscale image via zi.tools API."""
        data = self._fetch(ids_str)

        # Try SVG first (native vector format)
        svg_content = data.get("svg", "")
        if svg_content:
            # The API returns filled outline polygons joined by ``|``, not SVG
            # elements: ``M 14,99 L 186,99 186,103 14,103|M ...``.  Inserting the
            # raw string into an <svg> renders nothing (the tool returned blank
            # images), so each segment has to become a <path>.
            segments = [s.strip() for s in svg_content.split("|") if s.strip()]
            body = "".join(f'<path d="{s}" fill="black"/>' for s in segments)
            svg_xml = (
                f'<svg xmlns="http://www.w3.org/2000/svg" '
                f'width="200" height="200" viewBox="0 0 200 200">'
                f'<rect width="200" height="200" fill="white"/>'
                f'<g transform="translate(0,0)">'
                f"{body}"
                f"</g></svg>"
            )
            png_data = cairosvg.svg2png(
                bytestring=svg_xml.encode("utf-8"),
                output_width=image_size,
                output_height=image_size,
            )
            if png_data:
                return Image.open(io.BytesIO(png_data)).convert("L")

        # Fallback: use kage data with our kage-engine
        kage_data = data.get("kage", "")
        if kage_data:
            try:

                _require_kage()
                k = Kage(ignore_component_version=True)
                k.font = Sans()

                strokes = k.get_each_strokes(kage_data)
                canvas = svgwrite.Drawing(size=("200", "200"))
                canvas.add(canvas.rect(insert=(0, 0), size=("100%", "100%"), fill="white"))
                k.font.drawer(canvas, strokes)
                svg_xml = canvas.tostring()
                png_data = cairosvg.svg2png(
                    bytestring=svg_xml.encode("utf-8"),
                    output_width=image_size,
                    output_height=image_size,
                )
                if png_data:
                    return Image.open(io.BytesIO(png_data)).convert("L")
            except Exception:
                pass

        return Image.new("L", (image_size, image_size), color=255)


def render_ids(ids_str, image_size=128, renderer=None):
    """One-shot: render IDS to 128x128 grayscale via zi.tools."""
    if renderer is None:
        renderer = ZiToolsRenderer()
    return renderer.render_ids(ids_str, image_size)
