"""Engine — high-level interface for rendering IDS to images."""

from __future__ import annotations

from .renderer import IDSRenderer, render_ids

__all__ = ["IDS2Image", "render_ids"]


class IDS2Image:
    """High-level engine for IDS-to-image rendering.

    Manages a reusable renderer with a component database.

    Parameters
    ----------
    component_db : Components, optional
        Kage-engine component database.  Pass ``None`` to use the
        built-in minimal DB.
    """

    def __init__(self, component_db=None):
        self._renderer = IDSRenderer(component_db) if component_db else IDSRenderer()

    def render(self, ids_str: str, image_size: int = 128):
        """Render an IDS string to a grayscale image.

        Parameters
        ----------
        ids_str : str
            IDS string (e.g. ``"⿰日月"``).
        image_size : int
            Output size in pixels (square).  Default: 128.

        Returns
        -------
        PIL.Image.Image
            8-bit grayscale image.
        """
        return self._renderer.render_ids(ids_str, image_size)
