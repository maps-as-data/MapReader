from __future__ import annotations

import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from mapreader import plot_confidence, summarise_confidence

matplotlib.use("Agg")


@pytest.fixture
def sample_dir():
    return pathlib.Path(__file__).resolve().parent.parent / "sample_files"


@pytest.fixture
def patch_df():
    return pd.DataFrame(
        {
            "parent_id": ["map_1.png"] * 10 + ["map_2.png"] * 10 + ["map_3.png"] * 2,
            "predicted_label": (["railspace"] * 5 + ["no"] * 5) * 2 + ["railspace"] * 2,
            "conf": [0.9] * 10 + [0.5, 0.6, 0.8, 0.9, 1.0] + [0.9] * 5 + [0.1] * 2,
        }
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_summarise_confidence(patch_df):
    df = summarise_confidence(patch_df, min_patches=5)
    assert df.index.tolist() == ["map_2.png", "map_1.png"]
    assert df.loc["map_2.png", "n_patches"] == 10
    assert df.loc["map_2.png", "n_uncertain"] == 2  # 0.8 is not below 0.8
    assert df.loc["map_2.png", "share_uncertain"] == pytest.approx(0.2)
    assert df.loc["map_2.png", "mean_conf"] == pytest.approx(0.83)
    assert df.loc["map_1.png", "share_uncertain"] == 0


def test_summarise_confidence_min_patches(patch_df, capsys):
    df = summarise_confidence(patch_df, min_patches=2)
    assert df.index.tolist() == ["map_3.png", "map_2.png", "map_1.png"]
    df = summarise_confidence(patch_df)
    assert len(df) == 0
    assert "Leaving out 3 of 3 parent images" in capsys.readouterr().out


@pytest.mark.parametrize("labels", ["railspace", ["railspace"]])
def test_summarise_confidence_labels(patch_df, labels):
    df = summarise_confidence(patch_df, labels=labels, min_patches=5)
    assert df["n_patches"].tolist() == [5, 5]
    assert df.loc["map_2.png", "share_uncertain"] == pytest.approx(0.4)


@pytest.mark.parametrize("suffix", ["csv", "geojson"])
def test_load_from_file(sample_dir, suffix):
    df = summarise_confidence(f"{sample_dir}/post_processing_patch_df.{suffix}")
    assert df.index.tolist() == ["cropped_74488689.png"]
    assert df["n_patches"].tolist() == [81]


def test_load_from_tsv(patch_df, tmp_path):
    patch_df.to_csv(tmp_path / "patch_df.tsv", sep="\t")
    df = summarise_confidence(tmp_path / "patch_df.tsv", min_patches=5, delimiter="\t")
    assert len(df) == 2


def test_plot_confidence(patch_df):
    ax = plot_confidence(patch_df)
    assert sum(bar.get_height() for bar in ax.patches) == pytest.approx(100)
    assert ax.get_title(loc="left") == "All patches (n = 22)"


def test_plot_confidence_min_conf(patch_df):
    _, ax = plt.subplots()
    assert plot_confidence(patch_df, "railspace", min_conf=0.8, ax=ax) is ax
    assert ax.get_title(loc="left") == "railspace (n = 12)\n33.3% below 0.8"


def test_plot_confidence_all_certain(patch_df):
    ax = plot_confidence(patch_df.assign(conf=1.0))
    assert sum(bar.get_height() for bar in ax.patches) == pytest.approx(100)


def test_errors(patch_df):
    with pytest.raises(ValueError, match="must be a path"):
        summarise_confidence(["fake"])
    with pytest.raises(ValueError, match="must contain the following columns"):
        summarise_confidence(patch_df.drop(columns="conf"))
    with pytest.raises(ValueError, match="No patches are predicted as"):
        summarise_confidence(patch_df, labels=["railspace", "fake"])
    with pytest.raises(ValueError, match="missing a confidence score"):
        plot_confidence(patch_df.assign(conf=None))
    with pytest.raises(ValueError, match="contains no patches"):
        plot_confidence(patch_df.iloc[:0])
