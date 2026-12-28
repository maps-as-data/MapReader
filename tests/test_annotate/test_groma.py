from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mapreader.annotate.groma import Groma


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    # keep settings out of the real ~/.config
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return tmp_path / "config"


@pytest.fixture
def map_dfs(tmp_path):
    # a 6 x 4 "map" of 10 x 10 patches: left half red, right half blue
    parent = Image.new("RGB", (60, 40), "red")
    parent.paste(Image.new("RGB", (30, 40), "blue"), (30, 0))
    parent_path = tmp_path / "map_1.png"
    parent.save(parent_path)

    (tmp_path / "patches").mkdir()
    rows = []
    for row in range(4):
        for col in range(6):
            bounds = (col * 10, row * 10, col * 10 + 10, row * 10 + 10)
            image_id = (
                f"patch-{bounds[0]}-{bounds[1]}-{bounds[2]}-{bounds[3]}-#map_1.png#.png"
            )
            path = tmp_path / "patches" / image_id
            parent.crop(bounds).save(path)
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": str(path),
                    "parent_id": "map_1.png",
                    "pixel_bounds": bounds,
                }
            )
    patch_df = pd.DataFrame(rows).set_index("image_id")
    parent_df = pd.DataFrame(
        {"image_id": ["map_1.png"], "image_path": [str(parent_path)]}
    ).set_index("image_id")
    return parent_df, patch_df, tmp_path


@pytest.fixture
def groma(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    return Groma(
        patch_df=patch_df,
        parent_df=parent_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        username="test",
        retrain_every=4,
    )


def cells(groma, image_ids):
    """Returns the cell numbers (as used by the browser) of the given patches."""
    order = list(groma.patch_df.index[groma._rows])
    return [order.index(x) for x in image_ids]


def left(groma):
    return [
        x for x in groma.patch_df.index if groma.patch_df.loc[x, "pixel_bounds"][0] < 30
    ]


def right(groma):
    return [
        x
        for x in groma.patch_df.index
        if groma.patch_df.loc[x, "pixel_bounds"][0] >= 30
    ]


def test_init(groma, map_dfs):
    _, _, tmp_path = map_dfs
    assert len(groma) == 24
    assert groma.labels == ["red", "blue"]
    assert groma.mode == "suggest"
    assert groma.parent_id == "map_1.png"
    assert groma._view._parent_size == [60, 40]
    assert len(groma._view._cells) == 24
    assert groma._view._cell_labels == [-1] * 24
    assert groma._view._overview.startswith("data:image/jpeg;base64,")
    assert groma.annotations_file == os.path.join(
        f"{tmp_path}/annotations", "task_#test#.csv"
    )
    # no labels yet, so no suggestions
    assert groma._view._cell_suggestions == [[-1, 0.0]] * 24


def test_display(groma):
    # Groma is a plain object that displays its widget, so ipywidgets' internals
    # cannot clash with its own methods
    import ipywidgets

    assert not isinstance(groma, ipywidgets.Widget)
    data, _ = groma._repr_mimebundle_()
    assert "application/vnd.jupyter.widget-view+json" in data
    assert data["text/plain"] == "Groma: 0 of 24 patches labelled"
    with pytest.raises(ValueError, match="mode"):
        groma.mode = "other"


def test_init_from_csv(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    patch_df.to_csv(tmp_path / "patch_df.csv")
    groma = Groma(
        patch_df=f"{tmp_path}/patch_df.csv",
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        features=None,
    )
    assert groma.patch_df["pixel_bounds"].iloc[0] == (0, 0, 10, 10)
    # no parent_df, so the parent is pieced together from its patches
    assert groma._view._parent_size == [60, 40]
    assert groma.augur is None


def test_init_errors(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    with pytest.raises(ValueError, match="between 1 and 9"):
        Groma(patch_df=patch_df, labels=[str(i) for i in range(10)])
    with pytest.raises(ValueError, match="mode"):
        Groma(patch_df=patch_df, labels=["a"], mode="other")
    with pytest.raises(ValueError, match="column: pixel_bounds"):
        Groma(patch_df=patch_df.drop(columns="pixel_bounds"), labels=["a"])
    with pytest.raises(ValueError, match="one row per patch"):
        Groma(patch_df=patch_df, labels=["a"], features=np.zeros((3, 2)))


def test_label_and_save(groma):
    first = groma.patch_df.index[0]
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, [first]), "label": 0}, []
    )
    assert groma.patch_df.loc[first, "label"] == "red"
    assert groma.patch_df.loc[first, "source"] == "human"
    assert groma._view._cell_labels[cells(groma, [first])[0]] == 0
    assert groma._view._stats["human"] == 1

    saved = pd.read_csv(groma.annotations_file, index_col=0)
    assert list(saved.columns) == [
        "label",
        "image_path",
        "parent_id",
        "pixel_bounds",
        "source",
        "suggested_label",
        "confidence",
        "model_version",
        "threshold",
        "annotated_at",
        "flag",
        "note",
    ]
    assert saved.loc[first, "label"] == "red"


def test_clear_and_undo(groma):
    ids = list(groma.patch_df.index[:3])
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, ids), "label": 1}, []
    )
    groma._on_custom_msg(None, {"kind": "clear", "cells": cells(groma, ids[:1])}, [])
    assert pd.isna(groma.patch_df.loc[ids[0], "label"])
    assert groma._view._stats["labelled"] == 2
    groma._on_custom_msg(None, {"kind": "undo"}, [])
    assert groma.patch_df.loc[ids[0], "label"] == "blue"
    groma.undo()
    assert groma._view._stats["labelled"] == 0
    assert len(groma.get_labelled_data()) == 0


def test_suggest_and_accept(groma):
    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:2]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    # retrain_every=4, so suggestions are ready now
    assert groma.augur.version == 1
    suggestions = dict(
        zip(groma.patch_df.index[groma._rows], groma._view._cell_suggestions)
    )
    assert all(suggestions[x][0] == 0 for x in red)
    assert all(suggestions[x][0] == 1 for x in blue)

    groma.threshold = 0.5
    assert groma._view._stats["acceptable"] == 20
    n = groma.accept()
    assert n == 20
    labelled = groma.get_labelled_data()
    assert (labelled.loc[red, "label"] == "red").all()
    assert (labelled.loc[blue, "label"] == "blue").all()
    assert (labelled["source"] == "accepted").sum() == 20
    assert groma._view._stats["accepted"] == 20

    # one bulk accept is one undo step, across labels
    groma.undo()
    assert groma._view._stats["labelled"] == 4


def test_accept_respects_threshold(groma):
    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:2]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    _, confidence = groma.augur.suggest()
    unlabelled = groma._y < 0
    groma.threshold = float(np.median(confidence[unlabelled]))
    expected = int((unlabelled & (confidence >= groma.threshold)).sum())
    assert groma._view._stats["acceptable"] == expected
    # accepting a selection only takes the patches at or above the threshold
    groma._on_custom_msg(None, {"kind": "accept", "cells": list(range(24))}, [])
    assert groma._view._stats["accepted"] == expected
    assert groma.accept(threshold=1.01) == 0


def test_accept_warns_until_calibrated(groma, capsys):
    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:2]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    groma.threshold = 0.5
    capsys.readouterr()

    # nothing checked by hand yet: accepted anyway, with a warning
    assert groma.accept() == 20
    assert "Only 0 suggestions" in capsys.readouterr().out
    groma.undo()

    # hand labels made while suggestions were shown, all in agreement
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[2:4]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[2:4]), "label": 1}, []
    )
    groma.min_checked = 4
    capsys.readouterr()
    assert groma.accept() == 16
    assert "[WARNING]" not in capsys.readouterr().out
    groma.undo()

    # hand labels that contradict the suggestions
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[4:10]), "label": 1}, []
    )
    capsys.readouterr()
    groma.accept()
    assert "agreed with only" in capsys.readouterr().out


def test_annotations_file_loads_for_training(groma):
    from mapreader.classify.load_annotations import AnnotationsLoader

    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:2]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    groma.threshold = 0.5
    groma.accept()

    annots = AnnotationsLoader()
    annots.load(groma.annotations_file)
    assert sorted(annots.annotations.index) == sorted(red[:2] + blue[:2])
    assert set(annots.labels_map.values()) == {"red", "blue"}
    assert annots.annotations["image_path"].map(os.path.exists).all()

    annots = AnnotationsLoader()
    annots.load(groma.annotations_file, include_accepted=True)
    assert len(annots.annotations) == 24


def test_iiif_parent(map_dfs, monkeypatch):
    from test_iiif import BASE, FakeServer

    import mapreader.annotate.groma as groma_module
    from mapreader.annotate.iiif import IIIFImage

    parent_df, patch_df, tmp_path = map_dfs
    server = FakeServer(Image.open(parent_df["image_path"].iloc[0]).convert("RGB"))
    monkeypatch.setattr(
        groma_module,
        "IIIFImage",
        lambda url: IIIFImage(
            url, cache_dir=tmp_path / "cache", session=server, min_interval=0
        ),
    )
    parent_df["iiif_service"] = [BASE]
    groma = Groma(
        patch_df=patch_df,
        parent_df=parent_df.drop(columns="image_path"),
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
    )
    assert groma._view._parent_size == [60, 40]
    assert groma._view._overview.startswith("data:image/jpeg")
    assert groma._view._tiles == {
        "id": BASE,
        "version": 2,
        "width": 60,
        "height": 40,
        "tile_width": 128,
        "tile_height": 128,
        "scales": [1, 2, 4, 8],
    }
    assert any("/0,0,60,40/" in url for url in server.urls)


def test_iiif_parent_unreachable(map_dfs, monkeypatch, capsys):
    import mapreader.annotate.groma as groma_module

    def fail(url):
        raise OSError("no network")

    monkeypatch.setattr(groma_module, "IIIFImage", fail)
    parent_df, patch_df, tmp_path = map_dfs
    parent_df["iiif_service"] = ["https://iiif.example.org/image/map1"]
    groma = Groma(
        patch_df=patch_df,
        parent_df=parent_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
    )
    # falls back to the image on disk, without tiles
    assert "Could not read the IIIF image" in capsys.readouterr().out
    assert groma._view._tiles == {}
    assert groma._view._parent_size == [60, 40]


@pytest.fixture
def iiif_server(tmp_path, monkeypatch):
    """Groma's IIIF reading pointed at a fake server for a 1000 x 700 map."""
    from test_iiif import FakeServer, make_source

    import mapreader.annotate.groma as groma_module
    from mapreader.annotate import iiif as iiif_module

    server = FakeServer(make_source())
    monkeypatch.setattr(
        groma_module,
        "IIIFImage",
        lambda url: iiif_module.IIIFImage(
            url, cache_dir=tmp_path / "cache", session=server, min_interval=0
        ),
    )
    monkeypatch.setattr(
        groma_module,
        "image_services",
        lambda url: iiif_module.image_services(url, session=server),
    )
    return server


def test_from_iiif(iiif_server, tmp_path):
    from test_iiif import BASE, make_source

    groma = Groma.from_iiif(
        f"{BASE}/info.json",
        labels=["red", "blue"],
        patch_size=300,
        annotations_dir=f"{tmp_path}/annotations",
        metadata=pd.DataFrame(
            {
                "iiif_service": [f"{BASE}/info.json"],
                "name": ["Test sheet"],
                "published_date": [1900],
            }
        ),
    )
    # 4 x 3 patches, cut short at the right and bottom edges
    assert len(groma.patch_df) == 12
    assert groma.parent_df.index.tolist() == ["map1"]
    assert groma.parent_df.loc["map1", "iiif_service"] == BASE
    assert groma.parent_df.loc["map1", "name"] == "Test sheet"
    assert groma.parent_df.loc["map1", "published_date"] == 1900
    last = groma.patch_df.iloc[-1]
    assert last.name == "patch-900-600-1000-700-#map1#.png"
    assert tuple(last["pixel_bounds"]) == (900, 600, 1000, 700)
    assert last["image_path"] == f"{BASE}/900,600,100,100/full/0/default.jpg"

    # the map is shown from tiles; features came from tiles too, not per patch
    assert groma._view._tiles["id"] == BASE
    assert groma._view._parent_size == [1000, 700]
    assert groma.augur.features.shape[0] == 12
    tiles = [u for u in iiif_server.urls if not u.endswith("info.json")]
    assert "/900,600,100,100/" not in " ".join(tiles)

    # the focused patch is read at full size from the server
    groma._set_focus(0)
    assert groma._view._focus_image.startswith("data:image/png")
    expected = make_source().crop((0, 0, 300, 300))
    assert groma._patch_image(int(groma._rows[0])).size == expected.size

    # labels are saved with the region URLs as image paths
    groma._on_custom_msg(None, {"kind": "label", "cells": [0], "label": 0}, [])
    saved = pd.read_csv(groma.annotations_file, index_col=0)
    assert saved["image_path"].iloc[0].startswith(BASE)

    # and a resumed session needs no image descriptions again
    before = len(iiif_server.urls)
    Groma(
        patch_df=groma.patch_df,
        parent_df=groma.parent_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
    )
    assert not any(u.endswith("info.json") for u in iiif_server.urls[before:])


def test_from_iiif_names_maps_uniquely(iiif_server, tmp_path, monkeypatch):
    from test_iiif import BASE

    import mapreader.annotate.groma as groma_module

    # two services ending in the same name
    monkeypatch.setattr(
        groma_module,
        "image_services",
        lambda url: [(BASE, "a"), ("https://other.example.org/iiif/map1", "b")],
    )
    real = groma_module.IIIFImage
    monkeypatch.setattr(groma_module, "IIIFImage", lambda url: real(BASE))
    groma = Groma.from_iiif(
        "https://m",
        labels=["red", "blue"],
        patch_size=500,
        annotations_dir=f"{tmp_path}/annotations",
    )
    assert groma.parent_df.index.tolist() == ["map1", "map1_2"]
    assert groma.parent_df["name"].tolist() == ["a", "b"]


def test_export_iiif_patches(iiif_server, tmp_path):
    from test_iiif import BASE, make_source

    from mapreader.classify.load_annotations import AnnotationsLoader

    groma = Groma.from_iiif(
        BASE,
        labels=["red", "blue"],
        patch_size=300,
        annotations_dir=f"{tmp_path}/annotations",
        retrain_every=None,
    )
    full = "patch-300-0-600-300-#map1#.png"
    edge = "patch-900-600-1000-700-#map1#.png"
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, [full]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, [edge]), "label": 1}, []
    )
    # one accepted suggestion, exported with its source
    others = [x for x in groma.patch_df.index if x not in (full, edge)]
    groma.augur.probs = np.tile([0.99, 0.01], (len(groma.patch_df), 1))
    groma._accept_rows(np.array([groma.patch_df.index.get_loc(others[0])]))

    path = groma.export()
    assert path == os.path.join(
        f"{tmp_path}/annotations", f"task_#{groma.username}#_export.csv"
    )
    exported = pd.read_csv(path, index_col=0)
    assert len(exported) == 3
    patches_dir = tmp_path / "annotations" / f"task_#{groma.username}#_patches"
    assert exported.loc[full, "image_path"] == str((patches_dir / full).resolve())
    assert (
        exported.loc[full, "iiif_region"] == f"{BASE}/300,0,300,300/full/0/default.jpg"
    )

    source = make_source()
    saved = Image.open(patches_dir / full).convert("RGB")
    assert np.array_equal(
        np.asarray(saved), np.asarray(source.crop((300, 0, 600, 300)))
    )
    # an edge patch is padded to the full patch size, anchored top left
    padded = np.asarray(Image.open(patches_dir / edge).convert("RGB"))
    assert padded.shape == (300, 300, 3)
    assert np.array_equal(
        padded[:100, :100], np.asarray(source.crop((900, 600, 1000, 700)))
    )
    assert padded[100:, :].max() == 0 and padded[:, 100:].max() == 0

    # ready for training: hand labels by default, accepted ones on request
    annots = AnnotationsLoader()
    annots.load(path)
    assert sorted(annots.annotations.index) == sorted([full, edge])
    annots = AnnotationsLoader()
    annots.load(path, include_accepted=True)
    assert len(annots.annotations) == 3

    # an export can be resumed without reading the patches again
    before = len(iiif_server.urls)
    groma.export()
    assert len(iiif_server.urls) == before


def test_blind_mode(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    groma = Groma(
        patch_df=patch_df,
        parent_df=parent_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        mode="blind",
        retrain_every=2,
    )
    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:2]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    # a model is fitted, but its suggestions are hidden and cannot be accepted
    assert groma.augur.version >= 1
    assert groma._view._cell_suggestions == [[-1, 0.0]] * 24
    assert groma.accept(threshold=0) == 0

    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, [red[5]]), "label": 0}, []
    )
    row = groma.patch_df.loc[red[5]]
    assert row["source"] == "human_blind"
    # the hidden suggestion is recorded, for an unbiased calibration check
    assert row["suggested_label"] == "red"
    assert groma.calibration()["n"].sum() == 1

    groma._on_custom_msg(None, {"kind": "mode", "mode": "suggest"}, [])
    assert groma._view._cell_suggestions != [[-1, 0.0]] * 24


def test_next_and_focus(groma):
    groma.next()
    assert groma._view._query >= 0
    assert groma._view._focus == groma._view._query
    assert groma._view._focus_image.startswith("data:image/png;base64,")
    assert groma._view._cell_labels[groma._view._query] == -1

    groma._on_custom_msg(None, {"kind": "focus", "cell": 3}, [])
    assert groma._view._focus == 3
    assert groma._view._focus_info["id"] == groma.patch_df.index[groma._rows[3]]


def test_resume(groma, map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    red = left(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:3]), "label": 0}, []
    )
    resumed = Groma(
        patch_df=patch_df,
        parent_df=parent_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        username="test",
    )
    assert resumed._view._stats["labelled"] == 3
    assert (resumed.patch_df.loc[red[:3], "source"] == "human").all()


def test_set_suggestions(groma):
    probs = pd.DataFrame(0.0, index=groma.patch_df.index, columns=["red", "blue"])
    probs["blue"] = 1.0
    groma.set_suggestions(probs)
    assert groma.retrain_every is None
    assert all(k == 1 for k, _ in groma._view._cell_suggestions)
    with pytest.raises(ValueError, match="one row per patch"):
        groma.set_suggestions(np.zeros((2, 2)))


def test_get_labelled_data(groma):
    ids = list(groma.patch_df.index[:2])
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, ids), "label": 1}, []
    )
    labelled = groma.get_labelled_data(index_labels=True, provenance=False, notes=False)
    assert list(labelled.columns) == [
        "label",
        "image_path",
        "parent_id",
        "pixel_bounds",
    ]
    assert (labelled["label"] == 1).all()
    assert list(
        groma.get_labelled_data(
            include_paths=False, provenance=False, notes=False
        ).columns
    ) == [
        "label",
        "parent_id",
        "pixel_bounds",
    ]


def test_messages_from_browser(groma):
    # messages arrive through ipywidgets' own handler, as they do in Jupyter
    def from_browser(data):
        groma._view._handle_msg({"content": {"data": data}, "buffers": []})

    first = groma.patch_df.index[0]
    from_browser(
        {
            "method": "custom",
            "content": {"kind": "label", "cells": cells(groma, [first]), "label": 1},
        }
    )
    assert groma.patch_df.loc[first, "label"] == "blue"

    from_browser({"method": "update", "state": {"threshold": 0.75}})
    assert groma.threshold == 0.75


def test_undo_brings_back_patches(groma):
    sent = []
    groma._view.send = lambda content, buffers=None: sent.append(content)
    painted = cells(groma, list(groma.patch_df.index[3:6]))
    single = cells(groma, [groma.patch_df.index[20]])
    groma._on_custom_msg(None, {"kind": "label", "cells": painted, "label": 0}, [])
    groma._on_custom_msg(None, {"kind": "label", "cells": single, "label": 1}, [])
    groma._on_custom_msg(None, {"kind": "focus", "cell": 0}, [])

    # undoing one patch focuses it again
    groma.undo()
    assert groma._view._focus == single[0]
    assert sent[-1] == {"kind": "reveal", "cells": single}

    # undoing a painted selection focuses its first patch and reselects them all
    groma.undo()
    assert groma._view._focus == min(painted)
    assert sent[-1] == {"kind": "reveal", "cells": sorted(painted)}
    assert groma._view._stats["labelled"] == 0


def test_unsure(groma):
    ids = list(groma.patch_df.index[:2])
    groma._on_custom_msg(None, {"kind": "flag", "cells": cells(groma, ids)}, [])
    assert (groma.patch_df.loc[ids, "flag"] == "unsure").all()
    assert groma._view._stats["unsure"] == 2
    assert sum(groma._view._cell_flags) == 2
    # "next" skips patches marked unsure
    for _ in range(20):
        groma.next()
        assert groma.patch_df.index[groma._rows[groma._view._query]] not in ids
    # flagging again removes the flag; undo brings it back
    groma._on_custom_msg(None, {"kind": "flag", "cells": cells(groma, ids)}, [])
    assert groma.patch_df.loc[ids, "flag"].isna().all()
    groma.undo()
    assert (groma.patch_df.loc[ids, "flag"] == "unsure").all()


def test_notes(groma, map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    first, second = groma.patch_df.index[:2]
    groma._on_custom_msg(
        None,
        {"kind": "note", "cell": cells(groma, [first])[0], "text": " a mill? "},
        [],
    )
    groma._on_custom_msg(None, {"kind": "flag", "cells": cells(groma, [second])}, [])
    assert groma.patch_df.loc[first, "note"] == "a mill?"
    assert groma._view._cell_notes[cells(groma, [first])[0]] == 1
    assert list(groma.get_notes().index) == [first, second]

    # notes and flags of unlabelled patches are kept in their own file
    resumed = Groma(
        patch_df=patch_df,
        parent_df=parent_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        username="test",
    )
    assert resumed.patch_df.loc[first, "note"] == "a mill?"
    assert resumed.patch_df.loc[second, "flag"] == "unsure"

    # an empty note removes it
    groma._on_custom_msg(
        None, {"kind": "note", "cell": cells(groma, [first])[0], "text": ""}, []
    )
    assert list(groma.get_notes().index) == [second]


def test_codebook(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    example = patch_df.index[0]
    groma = Groma(
        patch_df=patch_df,
        parent_df=parent_df,
        labels=["red", "blue"],
        codebook={
            "red": "Patches that are mostly red.",
            "blue": {"description": "Mostly blue.", "examples": [example]},
        },
        annotations_dir=f"{tmp_path}/annotations",
        username="test",
    )
    assert groma.codebook["red"] == {
        "description": "Patches that are mostly red.",
        "examples": [],
    }
    entry = groma._view._codebook[1]
    assert entry["description"] == "Mostly blue."
    assert entry["examples"][0]["id"] == example
    assert entry["examples"][0]["thumb"].startswith("data:image/jpeg;base64,")

    # pinning needs a label
    sent = []
    groma._view.send = lambda content, buffers=None: sent.append(content)
    red = left(groma)[0]
    groma._on_custom_msg(None, {"kind": "example", "cell": cells(groma, [red])[0]}, [])
    assert sent[-1]["kind"] == "toast"
    assert groma.codebook["red"]["examples"] == []
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, [red]), "label": 0}, []
    )
    groma._on_custom_msg(None, {"kind": "example", "cell": cells(groma, [red])[0]}, [])
    assert groma.codebook["red"]["examples"] == [red]

    # pinned examples are saved and come back without passing the codebook again
    resumed = Groma(
        patch_df=patch_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        username="test",
        features=None,
    )
    assert resumed.codebook["red"]["examples"] == [red]


def test_codebook_file(map_dfs, tmp_path):
    parent_df, patch_df, _ = map_dfs
    path = tmp_path / "codebook.yaml"
    path.write_text("red: Mostly red.\nblue: Mostly blue.\ngreen: Not used.\n")
    groma = Groma(
        patch_df=patch_df,
        labels=["red", "blue"],
        codebook=path,
        annotations_dir=f"{tmp_path}/annotations",
        features=None,
    )
    assert groma.codebook["blue"]["description"] == "Mostly blue."
    with pytest.raises(ValueError, match="codebook"):
        Groma(patch_df=patch_df, labels=["red"], codebook=["red"], features=None)


def test_goto(groma):
    sent = []
    groma._view.send = lambda content, buffers=None: sent.append(content)
    target = groma.patch_df.index[10]
    groma._on_custom_msg(None, {"kind": "goto", "id": target}, [])
    assert groma._view._focus_info["id"] == target
    assert sent[-1] == {"kind": "reveal", "cells": cells(groma, [target])}
    with pytest.raises(ValueError, match="No patch"):
        groma.goto("nope")


def test_colours(map_dfs):
    _, patch_df, _ = map_dfs
    groma = Groma(
        patch_df=patch_df,
        labels=["a", "b"],
        colours=["#111111", "#222222"],
        features=None,
    )
    assert groma._view.colours == ["#111111", "#222222"]
    with pytest.raises(ValueError, match="one colour per label"):
        Groma(patch_df=patch_df, labels=["a", "b"], colours=["#111111"], features=None)


def test_review(groma):
    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:3]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    groma._on_custom_msg(None, {"kind": "review", "label": 0, "show": "all"}, [])
    review = groma._view._review
    assert review["total"] == 3
    assert [item["id"] for item in review["items"]] == red[:3]
    assert review["items"][0]["thumb"].startswith("data:image/jpeg;base64,")

    # relabelling from the review sheet addresses patches by row; the item
    # stays on the page with its new label
    row = review["items"][0]["row"]
    groma._on_custom_msg(None, {"kind": "label", "rows": [row], "label": 1}, [])
    assert groma.patch_df.iloc[row]["label"] == "blue"
    assert groma._view._review["items"][0]["label"] == 1
    assert groma._view._review["total"] == 3

    # a new query drops it
    groma.review(label="red")
    assert groma._view._review["total"] == 2
    groma.review(show="human")
    assert groma._view._review["total"] == 5

    groma._on_custom_msg(None, {"kind": "close_review"}, [])
    assert groma._view._review == {}
    with pytest.raises(ValueError, match="show"):
        groma.review(show="other")
    with pytest.raises(ValueError, match="not in"):
        groma.review(label="green")


def test_review_accepted_least_sure_first(groma):
    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:2]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    groma.accept(threshold=0)
    groma.review(show="accepted")
    confidence = [item["confidence"] for item in groma._view._review["items"]]
    assert len(confidence) == 20
    assert confidence == sorted(confidence)


def test_review_unsure_and_pages(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    big = pd.concat(
        [
            patch_df.rename(index=lambda x, i=i: f"{i}-{x}").assign(
                parent_id=f"map_{i}.png"
            )
            for i in range(3)
        ]
    )
    groma = Groma(
        patch_df=big,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        features=None,
    )
    groma._toggle_unsure(np.arange(len(big)))
    groma.review(show="unsure", page=1)
    review = groma._view._review
    assert (review["total"], review["pages"], review["page"]) == (72, 2, 1)
    assert len(review["items"]) == 24
    assert all(item["unsure"] for item in review["items"])
    # pages are clamped
    groma.review(show="unsure", page=9)
    assert groma._view._review["page"] == 1


def test_settings(groma, map_dfs, config_dir):
    parent_df, patch_df, tmp_path = map_dfs
    assert groma.settings["theme"] == "light"
    assert groma.settings["label_opacity"] == 0.38
    # the settings panel names the file actually used
    # shown with ~ for the home folder, which on Windows holds tmp_path
    assert os.path.expanduser(groma._view._settings_path) == str(
        config_dir / "mapreader" / "groma.json"
    )

    # a change in the settings panel is saved and applies label colours
    groma._view.settings = {
        **groma._view.settings,
        "theme": "dark",
        "colours": {"blue": "#123456"},
    }
    assert groma._view.colours[1] == "#123456"
    saved = json.loads((config_dir / "mapreader" / "groma.json").read_text())
    assert saved["theme"] == "dark"

    # saved settings come back, and settings passed in win
    resumed = Groma(
        patch_df=patch_df,
        labels=["red", "blue"],
        settings={"height": 900},
        annotations_dir=f"{tmp_path}/annotations",
        features=None,
    )
    assert resumed.settings["theme"] == "dark"
    assert resumed.settings["height"] == 900
    assert resumed._view.colours[1] == "#123456"

    resumed.settings = {"text_size": "large"}
    assert resumed.settings["text_size"] == "large"
    with pytest.raises(ValueError, match="theme"):
        resumed.settings = {"theme": "purple"}


def test_agreement_and_disagreements(groma, map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    ids = list(groma.patch_df.index[:6])
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, ids[:4]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, ids[4:]), "label": 1}, []
    )
    # a second annotator, and a file from the old Annotator (no provenance)
    other = Groma(
        patch_df=patch_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        username="ben",
        features=None,
    )
    other._on_custom_msg(
        None, {"kind": "label", "cells": cells(other, ids[:3]), "label": 0}, []
    )
    other._on_custom_msg(
        None, {"kind": "label", "cells": cells(other, ids[3:]), "label": 1}, []
    )
    pd.DataFrame({"label": ["red", "red"]}, index=ids[:2]).to_csv(
        f"{tmp_path}/annotations/task_#cleo#.csv"
    )

    table = groma.agreement()
    assert list(table.index) == [
        "ben & cleo",
        "ben & test",
        "cleo & test",
        "all",
    ]
    assert table.loc["ben & test", "patches"] == 6
    assert table.loc["ben & test", "agreement"] == pytest.approx(5 / 6)
    assert list(groma.disagreements().index) == [ids[3]]

    groma.review(show="disagree")
    items = groma._view._review["items"]
    assert [item["id"] for item in items] == [ids[3]]
    assert items[0]["others"] == "ben: blue"


def test_agreement_ignores_accepted(groma, map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:2]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    groma.accept(threshold=0)
    other = Groma(
        patch_df=patch_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        username="ben",
        features=None,
    )
    other._on_custom_msg(
        None, {"kind": "label", "cells": cells(other, red), "label": 0}, []
    )
    assert groma.agreement().loc["ben & test", "patches"] == 2
    assert groma.agreement(include_accepted=True).loc["ben & test", "patches"] == 12


def test_report(groma, map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    red, blue = left(groma), right(groma)
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:2]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:2]), "label": 1}, []
    )
    groma.accept(threshold=0.6)
    groma._on_custom_msg(None, {"kind": "flag", "cells": cells(groma, [red[-1]])}, [])

    report = groma.report(path=tmp_path / "report.md")
    assert report._repr_markdown_() == report
    assert (tmp_path / "report.md").read_text() == report
    assert report.startswith("# Annotation report: task")
    assert "patches (" in report
    assert "4 labels were made by hand" in report
    assert "from 1 parent image were labelled" in report
    assert "1 patch was marked unsure and 0 have notes" in report
    assert "at a confidence of at least 0.60" in report
    assert "logistic regression on colour features" in report
    assert "accepted suggestions were not used to train the suggestions" in report
    assert "include_accepted=True" in report
    assert "| red | 2 | 0 |" in report
    # the threshold of each accepted suggestion is recorded
    accepted = groma.get_labelled_data().query("source == 'accepted'")
    assert (accepted["threshold"] == 0.6).all()


def test_sheet_context(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    parent_df = parent_df.assign(
        name="Edinburghshire, Sheet 2",
        url="https://maps.nls.uk/view/74488689",
        published_date=1854,
        coordinates=[(-4.0, 55.0, -3.0, 56.0)],
        crs="EPSG:4326",
    )
    groma = Groma(
        patch_df=patch_df,
        parent_df=parent_df,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        features=None,
    )
    sheet = groma._view._sheet
    assert sheet["id"] == "map_1.png"
    assert ["name", "Edinburghshire, Sheet 2"] in sheet["fields"]
    assert ["published date", "1854"] in sheet["fields"]
    assert sheet["url"] == "https://maps.nls.uk/view/74488689"

    # the patch at pixels (0, 0, 10, 10) lies in the north-west corner
    groma.goto(groma.patch_df.index[0])
    info = groma._view._focus_info
    assert info["lat"] == pytest.approx(55.875)
    assert info["lon"] == pytest.approx(-4 + 5 / 60)
    assert info["links"][1][0] == "OpenStreetMap"
    assert info["links"][1][1].startswith(
        "https://www.openstreetmap.org/#map=17/55.875/"
    )


def test_patch_coordinates_and_custom_links(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    patch_df = patch_df.assign(coordinates=str((-3.5, 55.5, -3.4, 55.6)))
    groma = Groma(
        patch_df=patch_df,
        labels=["red", "blue"],
        context_links={"Elsewhere": "https://example.org/{zoom}/{lat}/{lon}"},
        annotations_dir=f"{tmp_path}/annotations",
        features=None,
    )
    groma.goto(groma.patch_df.index[3])
    info = groma._view._focus_info
    assert (info["lat"], info["lon"]) == (55.55, -3.45)
    assert info["links"] == [["Elsewhere", "https://example.org/17/55.55/-3.45"]]


def test_no_location(groma):
    groma.goto(groma.patch_df.index[0])
    assert "lat" not in groma._view._focus_info
    assert groma._view._sheet == {"id": "map_1.png", "fields": [], "url": ""}


def test_sample_blind(map_dfs):
    parent_df, patch_df, tmp_path = map_dfs
    # three parents of 24 patches, one with half its patches already labelled
    big = pd.concat(
        [
            patch_df.rename(index=lambda x, i=i: f"{i}-{x}").assign(
                parent_id=f"map_{i}.png"
            )
            for i in range(3)
        ]
    )
    groma = Groma(
        patch_df=big,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        username="anna",
        features=None,
    )
    groma._set_labels(np.arange(12), 0)
    sample = groma.sample_blind(n=12, seed=1)
    assert len(sample) == len(set(sample)) == 12
    assert groma.mode == "blind"
    # spread over parents in proportion to their unlabelled patches (12, 24, 24)
    parents = big.loc[sample, "parent_id"].value_counts().to_dict()
    assert parents == {"map_0.png": 2, "map_1.png": 5, "map_2.png": 5}
    assert not set(sample) & set(big.index[:12])

    # next goes through the sample in order
    groma.next()
    assert groma._view._focus_info["id"] == sample[0]
    groma._on_custom_msg(
        None, {"kind": "label", "rows": [big.index.get_loc(sample[0])], "label": 1}, []
    )
    groma.next()
    assert groma._view._focus_info["id"] == sample[1]
    assert groma._view._stats["blind_sample"] == [1, 12]

    # another annotator of the task gets the same sample
    other = Groma(
        patch_df=big,
        labels=["red", "blue"],
        annotations_dir=f"{tmp_path}/annotations",
        username="ben",
        features=None,
    )
    assert other.sample_blind(n=12) == sample
    assert other.sample_blind(n=12, seed=2, resample=True) != sample
    assert "set aside for blind labelling (1 done)" in groma.report()

    with pytest.raises(ValueError, match="unlabelled"):
        groma.sample_blind(n=100, resample=True)


def test_from_folder(tmp_path):
    maps = tmp_path / "maps"
    maps.mkdir()
    for name, colour in [("map_a.png", "red"), ("map_b.png", "blue")]:
        Image.new("RGB", (60, 40), colour).save(maps / name)
    groma = Groma.from_folder(
        maps,
        labels=["red", "blue"],
        patch_size=20,
        patches_dir=tmp_path / "patches",
        annotations_dir=f"{tmp_path}/annotations",
        features=None,
    )
    assert len(groma) == 12
    assert sorted(groma._view.parent_ids) == ["map_a.png", "map_b.png"]

    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="No map images"):
        Groma.from_folder(tmp_path / "empty", labels=["a"])


def test_helpful_errors(map_dfs):
    _, patch_df, _ = map_dfs
    moved = patch_df.assign(image_path=lambda df: df["image_path"] + ".moved")
    with pytest.raises(
        FileNotFoundError, match="24 of 24 patch images cannot be found"
    ):
        Groma(patch_df=moved, labels=["a"])
    with pytest.raises(ValueError, match="convert_images"):
        Groma(patch_df=patch_df.drop(columns="parent_id"), labels=["a"])


def test_intro_shown_until_seen(groma):
    assert groma.settings["seen_intro"] is False
    groma.settings = {"seen_intro": True}
    assert groma.settings["seen_intro"] is True


def make_groma(map_dfs, patch_df=None, labels=("red", "blue"), **kwargs):
    parent_df, all_patches, tmp_path = map_dfs
    kwargs.setdefault("username", "test")
    return Groma(
        patch_df=all_patches if patch_df is None else patch_df,
        parent_df=parent_df,
        labels=list(labels),
        annotations_dir=f"{tmp_path}/annotations",
        **kwargs,
    )


def test_resume_keeps_labels_as_written(map_dfs):
    groma = make_groma(map_dfs, labels=["1", "None", "2"])
    groma._on_custom_msg(None, {"kind": "label", "cells": [0, 1], "label": 0}, [])
    groma._on_custom_msg(None, {"kind": "label", "cells": [2], "label": 1}, [])

    resumed = make_groma(map_dfs, labels=["1", "None", "2"])
    assert resumed._view._stats["labelled"] == 3
    assert list(resumed.get_labelled_data()["label"]) == ["1", "1", "None"]


def test_save_keeps_annotations_of_patches_not_loaded(map_dfs):
    patch_df = map_dfs[1]
    groma = make_groma(map_dfs)
    groma._on_custom_msg(None, {"kind": "label", "cells": [0, 1, 2], "label": 0}, [])

    # a later session on part of the patches only
    part = make_groma(map_dfs, patch_df=patch_df.iloc[12:])
    part._on_custom_msg(None, {"kind": "label", "cells": [0], "label": 1}, [])
    saved = pd.read_csv(groma.annotations_file, index_col=0)
    assert len(saved) == 4
    assert saved.loc[patch_df.index[12], "label"] == "blue"


def test_two_sessions_keep_each_others_labels(map_dfs):
    first = make_groma(map_dfs)
    second = make_groma(map_dfs)
    first._on_custom_msg(None, {"kind": "label", "cells": [0, 1, 2], "label": 0}, [])
    second._on_custom_msg(None, {"kind": "label", "cells": [5], "label": 1}, [])
    assert len(pd.read_csv(first.annotations_file)) == 4

    # a label cleared in one session is removed from the file
    second._on_custom_msg(None, {"kind": "clear", "cells": [5]}, [])
    first._on_custom_msg(None, {"kind": "label", "cells": [3], "label": 0}, [])
    saved = pd.read_csv(first.annotations_file, index_col=0)
    assert len(saved) == 4
    assert first.patch_df.index[first._rows[5]] not in saved.index


def test_notes_of_two_sessions_are_kept(map_dfs):
    first = make_groma(map_dfs)
    second = make_groma(map_dfs)
    first._on_custom_msg(None, {"kind": "note", "cell": 0, "text": "a mill?"}, [])
    second._on_custom_msg(None, {"kind": "flag", "cells": [4]}, [])
    notes = pd.read_csv(first.notes_file, index_col=0)
    assert len(notes) == 2


def test_unreadable_annotations_file(map_dfs):
    groma = make_groma(map_dfs)
    groma._on_custom_msg(None, {"kind": "label", "cells": [0, 1, 2], "label": 0}, [])
    with open(groma.annotations_file) as f:
        text = f.read()

    # an empty file is no annotations
    with open(groma.annotations_file, "w") as f:
        f.write("")
    assert make_groma(map_dfs)._view._stats["labelled"] == 0

    # a damaged file is reported, not overwritten
    with open(groma.annotations_file, "w") as f:
        f.write(text + '"cut off,red\n')
    with pytest.raises(ValueError, match="cannot be read"):
        make_groma(map_dfs)


def test_damaged_file_moved_aside_when_saving(groma):
    groma._on_custom_msg(None, {"kind": "label", "cells": [0], "label": 0}, [])
    with open(groma.annotations_file, "w") as f:
        f.write('image_id,label\n"x,red\n')
    groma._on_custom_msg(None, {"kind": "label", "cells": [1], "label": 0}, [])
    assert os.path.exists(groma.annotations_file + ".unreadable")
    assert len(pd.read_csv(groma.annotations_file)) == 2


def test_no_username_warns(map_dfs, capsys):
    make_groma(map_dfs, username=None)
    assert "No ``username`` given" in capsys.readouterr().out


def test_repeated_ids(map_dfs):
    patch_df = map_dfs[1]
    with pytest.raises(ValueError, match="more than once"):
        make_groma(map_dfs, patch_df=pd.concat([patch_df, patch_df.iloc[:2]]))


def test_label_out_of_range_ignored(groma):
    for label in (7, -5):
        groma._on_custom_msg(None, {"kind": "label", "cells": [0], "label": label}, [])
    assert groma._view._stats["labelled"] == 0
    assert groma._undo == []


def test_unusable_colleague_files(groma, map_dfs, capsys):
    annotations = map_dfs[2] / "annotations"
    groma._on_custom_msg(None, {"kind": "label", "cells": [0, 1], "label": 0}, [])
    (annotations / "task_#empty#.csv").write_text("")
    (annotations / "task_#odd#.csv").write_text("image_id,other\nx,1\n")
    assert "Annotators:" not in groma.report()  # only one usable file
    groma.agreement()
    groma.review(show="disagree")
    out = capsys.readouterr().out
    assert out.count("Leaving out") == 2


def test_blind_label_after_suggestion_shown(map_dfs):
    groma = make_groma(map_dfs, retrain_every=2)
    red, blue = left(groma), [x for x in groma.patch_df.index if x not in left(groma)]
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, red[:3]), "label": 0}, []
    )
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[:3]), "label": 1}, []
    )
    assert groma._view._cell_suggestions[cells(groma, blue[3:4])[0]][0] == 1
    groma.mode = "blind"
    groma._on_custom_msg(
        None, {"kind": "label", "cells": cells(groma, blue[3:4]), "label": 1}, []
    )
    assert groma.patch_df.loc[blue[3], "source"] == "human"

    # suggestions never shown: blind
    fresh = make_groma(map_dfs, username="other", mode="blind", retrain_every=2)
    fresh._on_custom_msg(
        None, {"kind": "label", "cells": cells(fresh, red[:3]), "label": 0}, []
    )
    fresh._on_custom_msg(
        None, {"kind": "label", "cells": cells(fresh, blue[:3]), "label": 1}, []
    )
    fresh._on_custom_msg(
        None, {"kind": "label", "cells": cells(fresh, blue[3:4]), "label": 1}, []
    )
    assert fresh.patch_df.loc[blue[3], "source"] == "human_blind"


def test_iiif_parent_tried_again(map_dfs, monkeypatch, capsys):
    import mapreader.annotate.groma as groma_module

    calls = []

    def flaky(url):
        calls.append(url)
        raise OSError("no network")

    monkeypatch.setattr(groma_module, "IIIFImage", flaky)
    parent_df = map_dfs[0]
    parent_df["iiif_service"] = ["https://iiif.example.org/image/map1"]
    groma = make_groma(map_dfs)
    tries = len(calls)
    assert groma._iiif_image("map_1.png") is None
    assert len(calls) == tries  # not again straight away
    groma.iiif_retry = 0
    assert groma._iiif_image("map_1.png") is None
    assert len(calls) == tries + 1
    assert capsys.readouterr().out.count("Could not read the IIIF image") == 1
