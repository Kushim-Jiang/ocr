"""Load GlyphWiki dump data into kage-engine component database."""

from __future__ import annotations

import csv
from pathlib import Path


def load_glyphwiki_dump(
    dump_path: str | Path,
    ignore_version: bool = True,
    progress: bool = True,
) -> "Components":  # noqa: F821
    """Load a GlyphWiki dump file into a kage-engine ``Components`` instance.

    Parameters
    ----------
    dump_path : str | Path
        Path to ``dump_newest_only.txt`` or ``dump_all_versions.txt``.
    ignore_version : bool
        Whether to ignore ``@version`` suffixes in component references.
        Default: ``True`` (recommended for ``dump_newest_only.txt``).
    progress : bool
        Show a ``tqdm`` progress bar.  Default: ``True``.

    Returns
    -------
    Components
        Populated component database ready to pass to ``KageRenderer``.
    """
    from kage.components import Components

    comp = Components(ignore_version=ignore_version)
    dump_path = Path(dump_path)

    with open(dump_path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        # Skip header lines
        next(reader)
        next(reader)

        rows = list(reader)

    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(rows, desc="Loading GlyphWiki")
        except ImportError:
            iterator = rows
    else:
        iterator = rows

    for row in iterator:
        name = row[0].strip() if len(row) > 0 else ""
        if not name:
            continue
        data = row[2].strip() if len(row) > 2 else ""
        comp.push(name, data)

    return comp


def make_kage_renderer(
    dump_path: str | Path | None = None,
) -> "KageRenderer":  # noqa: F821
    """Create a ``KageRenderer`` pre-loaded with GlyphWiki data.

    Parameters
    ----------
    dump_path : str | Path, optional
        Path to a GlyphWiki dump file.  If ``None``, looks for
        ``temp/dump/dump_newest_only.txt`` relative to the ``ids2img`` package.

    Returns
    -------
    KageRenderer
    """
    from .renderer import KageRenderer

    if dump_path is None:
        dump_path = Path(__file__).resolve().parent.parent / "temp" / "dump" / "dump_newest_only.txt"

    comp = load_glyphwiki_dump(dump_path)
    return KageRenderer(component_db=comp)
