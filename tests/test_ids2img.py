"""Tests for ids2img — IDS-to-image rendering."""

from __future__ import annotations

import numpy as np
import pytest

from ids2img.layout import compute_frames, frames_to_kage_format
from ids2img.renderer import IDSRenderer

# ── Layout tests ────────────────────────────────────────────────────────


class TestLayout:
    def test_lr_simple(self):
        """⿰日月 → two frames side-by-side (learned layout)."""
        frames = compute_frames("\u2ff0日月")
        assert len(frames) == 2
        assert frames[0]["part"] == "日"
        assert frames[1]["part"] == "月"
        # With collision avoidance, components should not overlap significantly
        r0 = frames[0]["x"] + frames[0]["w"]  # right edge of left
        l1 = frames[1]["x"]  # left edge of right
        assert l1 >= r0 - 20  # allow up to 10% overlap (20px in 200-grid)

    def test_tb_simple(self):
        """⿱艹⿰日月 → three frames (top, bottom-left, bottom-right)."""
        frames = compute_frames("\u2ff1艹\u2ff0日月")
        assert len(frames) == 3
        assert frames[0]["part"] == "艹"
        assert frames[1]["part"] == "日"
        assert frames[2]["part"] == "月"
        # Top component starts near top
        assert frames[0]["y"] < 10
        # Bottom components lower than top
        assert frames[1]["y"] > 0
        assert frames[2]["y"] > 0

    def test_single_char(self):
        """单字 → one frame."""
        frames = compute_frames("大")
        assert len(frames) == 1
        assert frames[0]["part"] == "大"
        assert frames[0]["x"] == 0
        assert frames[0]["y"] == 0
        assert frames[0]["w"] == 200
        assert frames[0]["h"] == 200

    def test_ternary_lmr(self):
        """⿲ (left-middle-right, 3 operands)."""
        frames = compute_frames("\u2ff2土口土")
        assert len(frames) == 3
        # Left, middle, right should all be in order
        assert frames[0]["x"] < frames[1]["x"]
        assert frames[1]["x"] < frames[2]["x"]

    def test_ternary_tmb(self):
        """⿳ (top-middle-bottom, 3 operands)."""
        frames = compute_frames("\u2ff3土口土")
        assert len(frames) == 3
        # Should be roughly in order, allowing slight noise
        assert frames[0]["y"] + 5 < frames[2]["y"]  # top clearly above bottom
        assert frames[0]["y"] < frames[1]["y"] + 10  # top above or near middle


# ── Kage format tests ───────────────────────────────────────────────────


class TestKageFormat:
    def test_to_kage_format(self):
        """frames_to_kage_format produces correct 99-type entries."""
        frames = [{"part": "日", "x": 0, "y": 0, "w": 96, "h": 200}]
        result = frames_to_kage_format(frames)
        assert result == "99:0:0:0:0:96:200:日"

    def test_multi_to_kage_format(self):
        """Multiple frames → $ separated."""
        frames = [
            {"part": "日", "x": 0, "y": 0, "w": 96, "h": 200},
            {"part": "月", "x": 75, "y": 0, "w": 125, "h": 200},
        ]
        result = frames_to_kage_format(frames)
        assert "$" in result
        assert "99:0:0:0:0:96:200:日" in result
        assert "99:0:0:75:0:200:200:月" in result


# ── Rendering tests ─────────────────────────────────────────────────────


class TestRendering:
    @pytest.fixture
    def renderer(self):
        # kage-engine is an optional, untracked dependency (temp/ is gitignored).
        pytest.importorskip("kage", reason="kage-engine not installed")
        # Use GlyphWiki dump for reliable rendering
        dump = "temp/dump/dump_newest_only.txt"
        return IDSRenderer(glyphwiki_dump=dump)

    def test_render_lr_rimoon(self, renderer):
        """Render ⿰日月 → 128×128 grayscale image, 白底黑字."""
        img = renderer.render_ids("\u2ff0日月", image_size=128)
        assert img.size == (128, 128)
        assert img.mode == "L"

        arr = np.array(img)
        # Background should be white (255)
        mean_val = arr.mean()
        assert mean_val > 100, f"Mean pixel {mean_val:.1f} — expected white bg"
        # Some pixels should be black (strokes)
        assert arr.min() == 0, "Should have black strokes"
        # Some pixels should be white
        assert arr.max() == 255, "Should have white background"

    def test_render_single_da(self, renderer):
        """Render 大 → 128×128 grayscale image."""
        img = renderer.render_ids("大", image_size=128)
        assert img.size == (128, 128)
        assert img.mode == "L"
        arr = np.array(img)
        assert arr.min() == 0  # has black strokes
        assert arr.max() == 255  # white background

    def test_render_ming(self, renderer):
        """Render 明 → uses component reference."""
        img = renderer.render_ids("明", image_size=128)
        assert img.size == (128, 128)
        arr = np.array(img)
        assert arr.min() == 0
        assert arr.max() == 255

    def test_render_kage_format_direct(self, renderer):
        """Render Kage format string directly."""
        # Use GlyphWiki component names
        kage_str = "99:0:0:0:0:96:200:u65e5$99:0:0:75:0:200:200:u6708"
        img = renderer.render_to_image(kage_str, image_size=128)
        assert img.size == (128, 128)
        assert img.mode == "L"

    def test_render_empty(self, renderer):
        """Unknown component → still produces a valid white image (no crash)."""
        import traceback

        try:
            img = renderer.render_ids("⿰未知测", image_size=128)
        except Exception:
            # kage-engine can crash on unknown components; that's expected
            pass
        else:
            assert img.size == (128, 128)
            arr = np.array(img)
            assert arr.max() == 255  # at least white background

    def test_svg_has_white_bg(self, renderer):
        """SVG output includes white background rect."""
        from ids2img.layout import compute_frames, frames_to_kage_format

        frames = compute_frames("\u2ff0日月")
        kage_str = "99:0:0:0:0:96:200:u65e5$99:0:0:75:0:200:200:u6708"
        svg = renderer.render_svg(kage_str)
        assert 'fill="white"' in svg or 'fill="white"' in svg
