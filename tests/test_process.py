from __future__ import annotations

import pathlib

import pytest

from mapreader.process import process


@pytest.fixture
def sample_dir():
    return pathlib.Path(__file__).resolve().parent / "sample_files"


def test_preprocess_missing_gdal_translate(sample_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(process.shutil, "which", lambda _: None)
    save_dir = tmp_path / "preproc"
    with pytest.raises(ImportError, match="gdal_translate could not be found"):
        process.preprocess(f"{sample_dir}/cropped_geo.tif", str(save_dir))
    # nothing should have been written before the check
    assert not save_dir.exists()
