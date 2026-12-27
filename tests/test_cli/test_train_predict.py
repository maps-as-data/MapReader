from __future__ import annotations

import json

import pandas as pd
import pytest
from PIL import Image
from torch import nn

from mapreader.cli import steps


def _tiny_model():
    # Small enough to train in a second, and nothing to download.
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))


@pytest.fixture
def project(tmp_path):
    project = steps.init(tmp_path, source="local")
    # left half red ("railspace"), right half blue ("no")
    img = Image.new("RGB", (400, 400), "blue")
    img.paste((220, 30, 30), (0, 0, 200, 400))
    img.save(project.path("maps") / "map_1.png")
    steps.patchify(project, size=50)
    patches = pd.read_csv(project.path("patches") / "patch_df.csv", index_col=0)
    x_min = patches["pixel_bounds"].map(lambda b: int(b.strip("()").split(",")[0]))
    labels = pd.DataFrame(
        {
            "image_id": patches.index,
            "label": ["railspace" if x < 200 else "no" for x in x_min],
        }
    )
    labels.to_csv(project.path("annotations") / "railspace_#kalle#.csv", index=False)
    return project


def test_train_and_predict(project):
    scores = steps.train(
        project, "railspace", model=_tiny_model(), epochs=2, device="cpu"
    )
    out = project.path("models") / "railspace"
    assert (out / steps.MODEL_FILE).is_file()
    metrics = json.loads((out / "metrics.json").read_text())
    assert "fscore_macro" in metrics["test"]
    assert "loss" in metrics["epochs"]["train"]
    assert scores == metrics["test"]
    assert not (project.root / "tmp_checkpoints").exists()

    _, entry = project.log.last("train")
    assert entry["args"]["n_labels"] == 64
    assert entry["args"]["labels_map"] == {"0": "no", "1": "railspace"}
    assert "annotations/railspace_#kalle#.csv" in entry["inputs"]

    counts = steps.predict(project, "railspace", device="cpu")
    assert sum(counts.values()) == 64
    preds = pd.read_csv(project.path("predictions") / "railspace.csv", index_col=0)
    assert {"predicted_label", "pred", "conf"} <= set(preds.columns)
    assert len(preds) == 64

    states = {row["step"]: row["state"] for row in steps.status(project)}
    assert states["train"] == "done"
    assert states["predict"] == "done"

    # new labels make the model, and so the predictions, out of date
    labels_file = project.path("annotations") / "railspace_#kalle#.csv"
    labels_file.write_text(labels_file.read_text().replace(",no\n", ",railspace\n", 1))
    states = {row["step"]: row["state"] for row in steps.status(project)}
    assert states["train"] == "stale"
    assert states["predict"] == "stale"


def test_train_twice_needs_force(project):
    steps.train(project, "railspace", model=_tiny_model(), epochs=1, device="cpu")
    with pytest.raises(FileExistsError, match="already"):
        steps.train(project, "railspace", model=_tiny_model(), epochs=1, device="cpu")
    steps.train(
        project, "railspace", model=_tiny_model(), epochs=1, device="cpu", force=True
    )


def test_train_bad_split(project):
    with pytest.raises(ValueError, match="split"):
        steps.train(project, "railspace", split=(0.5, 0.2, 0.1))


def test_predict_without_model(project):
    with pytest.raises(ValueError, match="No model"):
        steps.predict(project, "railspace")
