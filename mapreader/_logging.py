"""Logging setup for MapReader.

Every module logs through ``logging.getLogger(__name__)``, so all messages sit
under the ``"mapreader"`` logger and can be controlled with the standard
:mod:`logging` machinery.

By default, MapReader shows ``INFO`` messages and above on ``stdout``, formatted
as ``[LEVEL] message`` (matching the output of earlier versions). This default
handler only emits while the root logger has no handlers of its own: once you
configure logging yourself (e.g. with :func:`logging.basicConfig`, or a file
handler on the root logger), MapReader's messages go to your handlers instead and
are not printed twice.

Examples
--------
Only show warnings and errors::

    import mapreader
    mapreader.set_log_level("WARNING")

Write MapReader's messages to a file instead::

    import logging
    logging.basicConfig(filename="mapreader.log", level=logging.INFO)
"""

from __future__ import annotations

import logging
import sys

LOGGER_NAME = "mapreader"
_FORMAT = "[%(levelname)s] %(message)s"


class _DefaultHandler(logging.StreamHandler):
    """Stream handler that always writes to the current ``sys.stdout``.

    Looking ``sys.stdout`` up on every write (rather than binding it once at
    import) keeps output working when it is swapped out later, as Jupyter and
    pytest do.
    """

    def __init__(self):
        super().__init__()
        self.setFormatter(logging.Formatter(_FORMAT))
        self.addFilter(_root_unconfigured)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):
        pass


def _root_unconfigured(record: logging.LogRecord) -> bool:
    """Emit through the default handler only if the user has not set up logging."""
    return not logging.getLogger().handlers


def _configure() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    if not any(isinstance(h, _DefaultHandler) for h in logger.handlers):
        logger.addHandler(_DefaultHandler())
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)


def set_log_level(level: int | str) -> None:
    """Set the level of MapReader's log messages.

    Parameters
    ----------
    level : int or str
        A :mod:`logging` level such as ``logging.WARNING`` or ``"WARNING"``.
        Messages below this level are not shown.
    """
    if isinstance(level, str):
        level = level.upper()
    logging.getLogger(LOGGER_NAME).setLevel(level)


_configure()
