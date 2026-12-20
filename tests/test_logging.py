from __future__ import annotations

import logging

import pytest

import mapreader  # noqa: F401  (sets up the "mapreader" logger)
from mapreader import set_log_level
from mapreader._logging import _DefaultHandler, _root_unconfigured

logger = logging.getLogger("mapreader.test")


@pytest.fixture
def no_root_handlers(monkeypatch):
    """Simulate a session where the user has not configured logging.

    pytest attaches its own handlers to the root logger for each test phase, so
    the default handler's "root is unconfigured" filter is switched off instead.
    """
    (handler,) = [
        h
        for h in logging.getLogger("mapreader").handlers
        if isinstance(h, _DefaultHandler)
    ]
    monkeypatch.setattr(handler, "filters", [])


@pytest.fixture(autouse=True)
def reset_level():
    level = logging.getLogger("mapreader").level
    yield
    logging.getLogger("mapreader").setLevel(level)


def test_default_output(no_root_handlers, capsys):
    logger.info("hello")
    logger.warning("careful")
    logger.debug("hidden")
    out, err = capsys.readouterr()
    assert out == "[INFO] hello\n[WARNING] careful\n"
    assert err == ""


def test_set_log_level(no_root_handlers, capsys):
    set_log_level("warning")
    logger.info("hello")
    logger.warning("careful")
    out, _ = capsys.readouterr()
    assert out == "[WARNING] careful\n"


def test_user_handlers_take_over(capsys, caplog):
    # pytest's caplog handler sits on the root logger, like a user's basicConfig
    logger.info("hello")
    out, _ = capsys.readouterr()
    assert out == ""
    assert caplog.messages == ["hello"]


def test_root_unconfigured(monkeypatch):
    record = logger.makeRecord("mapreader.test", logging.INFO, "", 0, "hi", (), None)
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    assert _root_unconfigured(record)
    monkeypatch.setattr(logging.getLogger(), "handlers", [logging.NullHandler()])
    assert not _root_unconfigured(record)
