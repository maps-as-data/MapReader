from __future__ import annotations

import pytest

from mapreader.process.process import preprocess, preprocess_all


def test_preprocess_raises():
    with pytest.raises(NotImplementedError, match="preprocess"):
        preprocess("map.tif", "out/")


def test_preprocess_all_raises():
    with pytest.raises(NotImplementedError, match="preprocess_all"):
        preprocess_all(["map.tif"], "out/")
