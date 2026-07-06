"""ids2img — Render IDS (Ideographic Description Sequences) to 128×128 grayscale images."""

from .engine import IDS2Image
from .renderer import IDSRenderer, ZiToolsRenderer, render_ids
from .layout import compute_frames, frames_to_kage_format
from .glyphwiki import load_glyphwiki_dump, make_kage_renderer

__all__ = [
    "IDS2Image",
    "IDSRenderer",
    "ZiToolsRenderer",
    "render_ids",
    "compute_frames",
    "frames_to_kage_format",
    "load_glyphwiki_dump",
    "make_kage_renderer",
]
