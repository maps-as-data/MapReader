from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mapreader.annotate.augur import (
    Augur,
    calibration_table,
    colour_features,
    grid_neighbours,
)


@pytest.fixture
def grid_df():
    # two parents: 4 x 3 patches and 2 x 2 patches, each 10 x 10 pixels
    rows = []
    for parent, (n_cols, n_rows) in {"map_a": (4, 3), "map_b": (2, 2)}.items():
        for row in range(n_rows):
            for col in range(n_cols):
                rows.append(
                    {
                        "image_id": f"patch-{col}-{row}-#{parent}#.png",
                        "parent_id": parent,
                        "pixel_bounds": (
                            col * 10,
                            row * 10,
                            col * 10 + 10,
                            row * 10 + 10,
                        ),
                    }
                )
    return pd.DataFrame(rows).set_index("image_id")


def test_colour_features(tmp_path):
    paths = []
    for i, colour in enumerate(["red", "blue", "white"]):
        path = tmp_path / f"patch_{i}.png"
        Image.new("RGB", (20, 20), colour).save(path)
        paths.append(path)
    features = colour_features(paths)
    assert features.shape[0] == 3
    assert np.isfinite(features).all()
    assert not np.allclose(features[0], features[1])


def test_grid_neighbours(grid_df):
    neighbours = grid_neighbours(grid_df)
    counts = np.asarray((neighbours > 0).sum(axis=1)).ravel()
    # map_a: corners have 3 neighbours, edges 5, the two inner patches 8
    assert counts[:12].tolist() == [3, 5, 5, 3, 5, 8, 8, 5, 3, 5, 5, 3]
    # map_b: every patch touches the other three, never patches on map_a
    assert counts[12:].tolist() == [3, 3, 3, 3]
    assert neighbours[12:, :12].nnz == 0
    np.testing.assert_allclose(np.asarray(neighbours.sum(axis=1)).ravel(), 1)


def test_augur_needs_two_labels():
    features = np.random.default_rng(0).normal(size=(10, 3))
    augur = Augur(features, ["a", "b"])
    y = np.full(10, -1)
    y[:3] = 0
    assert augur.fit(y) is False
    assert augur.suggest() is None
    assert augur.query(np.arange(10)) is None


def test_augur_fit_and_suggest():
    rng = np.random.default_rng(0)
    features = np.vstack([rng.normal(-3, 1, (20, 2)), rng.normal(3, 1, (20, 2))])
    y = np.full(40, -1)
    y[[0, 1, 2]] = 0
    y[[20, 21, 22]] = 1
    augur = Augur(features, ["a", "b", "c"])
    assert augur.fit(y) is True
    assert augur.version == 1
    label_idx, confidence = augur.suggest()
    assert (label_idx[:20] == 0).mean() > 0.9
    assert (label_idx[20:] == 1).mean() > 0.9
    # "c" has no examples so is never suggested
    assert augur.probs[:, 2].max() == 0
    assert ((confidence >= 0) & (confidence <= 1)).all()
    np.testing.assert_allclose(augur.probs.sum(axis=1), 1)


def test_augur_smoothing(grid_df):
    # features carry no signal, so suggestions come from the neighbours
    features = np.zeros((len(grid_df), 2))
    features[:, 0] = np.arange(len(grid_df)) % 2
    y = np.full(len(grid_df), -1)
    y[[0, 1, 4]] = 0
    y[[3, 7, 11, 10]] = 1
    y[[12, 13]] = 0
    y[[14, 15]] = 1
    plain = Augur(features, ["a", "b"])
    plain.fit(y)
    smoothed = Augur(features, ["a", "b"], grid_neighbours(grid_df), smoothing=0.5)
    smoothed.fit(y)
    # patch 5 is surrounded mostly by "a", patch 6 mostly by "b"
    assert smoothed.probs[5, 0] > plain.probs[5, 0]
    assert smoothed.probs[6, 1] > plain.probs[6, 1]
    np.testing.assert_allclose(smoothed.probs.sum(axis=1), 1)


def test_augur_query():
    features = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0], [-3.0], [3.0]])
    y = np.array([0, 0, -1, 1, 1, -1, -1])
    augur = Augur(features, ["a", "b"])
    augur.fit(y)
    # the patch halfway between the two labels is the least certain
    assert augur.query(np.array([2, 5, 6])) == 2
    assert augur.query(np.array([], dtype=int)) is None


def test_augur_errors():
    with pytest.raises(ValueError, match="smoothing"):
        Augur(np.zeros((2, 2)), ["a", "b"], smoothing=2)


def test_calibration_table():
    annotations = pd.DataFrame(
        {
            "label": ["a", "a", "b", "b", "a"],
            "source": ["human", "human_blind", "human", "accepted", "human"],
            "suggested_label": ["a", "b", "b", "b", None],
            "confidence": [0.95, 0.96, 0.6, 0.99, None],
        }
    )
    table = calibration_table(annotations, bins=[0, 0.9, 1])
    high = table.loc[table.index[-1]]
    assert high["n"] == 2
    assert high["agreement"] == 0.5
    assert table["n"].sum() == 3
