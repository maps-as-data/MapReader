"""Smoke test run *inside* the MapReader image.

    docker run --rm -v "$PWD/container/smoke_test.py:/tmp/smoke_test.py:ro" \
        mapreader python /tmp/smoke_test.py [--text]

Checks that the core dependency stack imports and that the native geo/vision
libraries bundled in the wheels actually work, not just that they import.
"""

from __future__ import annotations

import importlib
import sys

CORE = [
    "mapreader",
    "torch",
    "torchvision",
    "geopandas",
    "rasterio",
    "pyogrio",
    "shapely",
    "pyproj",
    "cartopy",
    "cv2",
    "sklearn",
    "skimage",
    "tensorboard",
    "ipykernel",
    "ipywidgets",
    "parhugin",
]
TEXT = ["detectron2", "deepsolo", "dptext_detr", "maptextpipeline", "wordspotter"]
# mapreader/__init__.py swallows ImportErrors for these, so check them directly.
TEXT_RUNNERS = ["DeepSoloRunner", "DPTextDETRRunner", "MapTextRunner", "WordSpotterRunner"]


def check_imports(modules: list[str]) -> list[str]:
    failed = []
    for name in modules:
        try:
            mod = importlib.import_module(name)
            print(f"ok    {name:<16} {getattr(mod, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001 - report everything
            print(f"FAIL  {name:<16} {type(exc).__name__}: {exc}")
            failed.append(name)
    return failed


def check_text_runners() -> list[str]:
    import mapreader

    failed = []
    for name in TEXT_RUNNERS:
        ok = hasattr(mapreader, name)
        print(f"{'ok  ' if ok else 'FAIL'}  mapreader.{name}")
        if not ok:
            failed.append(name)
    return failed


def check_functionality() -> None:
    import numpy as np
    import rasterio
    import torch
    from pyproj import Transformer
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    # GDAL round-trip through rasterio's bundled libgdal
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", width=4, height=4, count=1, dtype="uint8",
            crs="EPSG:4326", transform=from_origin(0, 4, 1, 1),
        ) as ds:
            ds.write(np.ones((1, 4, 4), dtype="uint8"))
        with mem.open() as ds:
            assert ds.read().sum() == 16
    print(f"ok    GDAL {rasterio.__gdal_version__} GeoTIFF round-trip")

    # PROJ database is present
    x, _ = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True).transform(-0.1, 51.5)
    assert 500_000 < x < 550_000
    print("ok    PROJ EPSG:4326 -> EPSG:27700")

    # A tiny forward pass through a torchvision model
    import torchvision

    model = torchvision.models.resnet18(weights=None).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 1000)
    print(f"ok    torch forward pass (CUDA available: {torch.cuda.is_available()})")


def main() -> int:
    text = "--text" in sys.argv
    failed = check_imports(CORE + (TEXT if text else []))
    if text:
        failed += check_text_runners()
    try:
        check_functionality()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL  functional check: {type(exc).__name__}: {exc}")
        failed.append("functional")
    print("PASSED" if not failed else f"FAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
