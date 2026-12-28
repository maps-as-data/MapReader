from __future__ import annotations

import pandas as pd
import pytest
from PIL import Image

from mapreader.cli import steps


def _add_map(project, name="map_1.png", size=(250, 200), coords=True):
    Image.new("RGB", size, "white").save(project.path("maps") / name)
    if coords:
        pd.DataFrame(
            {
                "name": [name],
                "coordinates": ["(-4.83, 55.78, -4.19, 56.05)"],
                "crs": ["EPSG:4326"],
            }
        ).to_csv(project.path("maps") / "metadata.csv")


@pytest.fixture
def project(tmp_path):
    return steps.init(tmp_path, source="local")


def test_patchify(project):
    _add_map(project)
    count = steps.patchify(project)
    # 250 x 200 px in 100 px patches: 3 x 2
    assert count == 6
    patches = project.path("patches")
    assert len(list((patches / "images").glob("*.png"))) == 6
    for name in (
        "patch_df.csv",
        "parent_df.csv",
        "patch_df.geojson",
        "parent_df.geojson",
    ):
        assert (patches / name).is_file()
    _, entry = project.log.last("patchify")
    assert entry["args"] == {
        "size": 100,
        "unit": "pixel",
        "overlap": 0.0,
        "skip_blank": False,
    }
    assert "maps/metadata.csv" in entry["inputs"]


def test_patchify_without_coordinates(project, capsys):
    _add_map(project, coords=False)
    assert steps.patchify(project, size=50) == 20
    assert not (project.path("patches") / "patch_df.geojson").exists()
    assert "no GeoJSON" in capsys.readouterr().out


def test_patchify_again_keeps_patches(project):
    _add_map(project)
    steps.patchify(project)
    first = sorted(
        p.stat().st_mtime_ns for p in project.path("patches").glob("images/*")
    )
    assert steps.patchify(project) == 6
    again = sorted(
        p.stat().st_mtime_ns for p in project.path("patches").glob("images/*")
    )
    assert first == again


def test_patchify_other_settings_needs_force(project):
    _add_map(project)
    steps.patchify(project)
    with pytest.raises(ValueError, match="other"):
        steps.patchify(project, size=50)
    assert steps.patchify(project, size=50, force=True) == 20
    assert len(list(project.path("patches").glob("images/*.png"))) == 20


def test_patchify_makes_download_stale_downstream(project):
    _add_map(project)
    steps.patchify(project)
    states = {row["step"]: row for row in steps.status(project)}
    assert states["patchify"]["state"] == "done"
    assert states["patchify"]["count"] == 6
    _add_map(project, name="map_2.png", coords=False)
    states = {row["step"]: row for row in steps.status(project)}
    assert states["patchify"]["state"] == "stale"


def test_patchify_no_maps(project):
    with pytest.raises(ValueError, match="No map images"):
        steps.patchify(project)


def test_patchify_mixed_types(project):
    _add_map(project, coords=False)
    Image.new("RGB", (10, 10)).save(project.path("maps") / "other.jpg")
    with pytest.raises(ValueError, match="more than one image type"):
        steps.patchify(project)
