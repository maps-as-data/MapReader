"""The ``mapreader`` command and MapReader projects.

Nothing here imports ``mapreader`` at module level: commands that need it
import it when they run, so ``mapreader status`` stays fast.
"""

from __future__ import annotations

import pathlib

from mapreader.cli.project import Project


def open(path: str | pathlib.Path = ".") -> Project:  # noqa: A001
    """Open the MapReader project that contains ``path``.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        The project folder, or any folder inside it, by default ".".

    Returns
    -------
    Project
        The project, with its settings and run log loaded.
    """
    return Project.find(path)


__all__ = ["Project", "open"]
