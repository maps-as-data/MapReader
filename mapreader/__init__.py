from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

# version
from . import _version

__version__ = _version.get_versions()["version"]

# The public classes and functions below are imported the first time they are
# used (PEP 562), not when ``mapreader`` is imported. This keeps
# ``import mapreader`` fast and means heavy dependencies such as torch are only
# loaded by the parts of MapReader that need them.
# Each name maps to ``(module, attribute)``; ``attribute`` is None for modules.
_LAZY_IMPORTS = {
    # download
    "SheetDownloader": ("mapreader.download.sheet_downloader", "SheetDownloader"),
    "IIIFDownloader": ("mapreader.download.iiif_downloader", "IIIFDownloader"),
    "Downloader": ("mapreader.download.downloader", "Downloader"),
    "create_polygon_from_latlons": (
        "mapreader.download.downloader_utils",
        "create_polygon_from_latlons",
    ),
    "create_line_from_latlons": (
        "mapreader.download.downloader_utils",
        "create_line_from_latlons",
    ),
    # load
    "MapImages": ("mapreader.load.images", "MapImages"),
    "loader": ("mapreader.load.loader", "loader"),
    "load_patches": ("mapreader.load.loader", "load_patches"),
    # annotate
    "Annotator": ("mapreader.annotate.annotator", "Annotator"),
    # classify
    "AnnotationsLoader": ("mapreader.classify.load_annotations", "AnnotationsLoader"),
    "PatchDataset": ("mapreader.classify.datasets", "PatchDataset"),
    "PatchContextDataset": ("mapreader.classify.datasets", "PatchContextDataset"),
    "ClassifierContainer": ("mapreader.classify.classifier", "ClassifierContainer"),
    "custom_models": ("mapreader.classify.custom_models", None),
    # spot_text
    "DeepSoloRunner": ("mapreader.spot_text.deepsolo_runner", "DeepSoloRunner"),
    "DPTextDETRRunner": ("mapreader.spot_text.dptext_detr_runner", "DPTextDETRRunner"),
    "MapTextRunner": ("mapreader.spot_text.maptext_runner", "MapTextRunner"),
    "WordSpotterRunner": (
        "mapreader.spot_text.wordspotter_runner",
        "WordSpotterRunner",
    ),
    # post process
    "ContextPostProcessor": (
        "mapreader.process.context_post_process",
        "ContextPostProcessor",
    ),
    "OcclusionAnalyzer": ("mapreader.process.occlusion_analysis", "OcclusionAnalyzer"),
    # utils
    "geo_utils": ("mapreader.load.geo_utils", None),
}

__all__ = [
    "SheetDownloader",
    "IIIFDownloader",
    "Downloader",
    "create_polygon_from_latlons",
    "create_line_from_latlons",
    "MapImages",
    "loader",
    "load_patches",
    "Annotator",
    "AnnotationsLoader",
    "PatchDataset",
    "PatchContextDataset",
    "ClassifierContainer",
    "custom_models",
    # the text spotting runners are left out as they need optional dependencies
    "ContextPostProcessor",
    "OcclusionAnalyzer",
    "geo_utils",
    "print_version",
]


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        # subpackages, e.g. ``mapreader.classify`` after ``import mapreader``
        try:
            return importlib.import_module(f"{__name__}.{name}")
        except ModuleNotFoundError as err:
            if err.name != f"{__name__}.{name}":
                raise
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}"
            ) from None

    module_name, attribute = _LAZY_IMPORTS[name]
    module = importlib.import_module(module_name)
    value = module if attribute is None else getattr(module, attribute)

    # cache it so this only runs once per name
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


if TYPE_CHECKING:  # pragma: no cover
    from mapreader.annotate.annotator import Annotator
    from mapreader.classify import custom_models
    from mapreader.classify.classifier import ClassifierContainer
    from mapreader.classify.datasets import PatchContextDataset, PatchDataset
    from mapreader.classify.load_annotations import AnnotationsLoader
    from mapreader.download.downloader import Downloader
    from mapreader.download.downloader_utils import (
        create_line_from_latlons,
        create_polygon_from_latlons,
    )
    from mapreader.download.iiif_downloader import IIIFDownloader
    from mapreader.download.sheet_downloader import SheetDownloader
    from mapreader.load import geo_utils
    from mapreader.load.images import MapImages
    from mapreader.load.loader import load_patches, loader
    from mapreader.process.context_post_process import ContextPostProcessor
    from mapreader.process.occlusion_analysis import OcclusionAnalyzer
    from mapreader.spot_text.deepsolo_runner import DeepSoloRunner  # noqa: F401
    from mapreader.spot_text.dptext_detr_runner import DPTextDETRRunner  # noqa: F401
    from mapreader.spot_text.maptext_runner import MapTextRunner  # noqa: F401
    from mapreader.spot_text.wordspotter_runner import WordSpotterRunner  # noqa: F401


def print_version():
    """Print the current version of mapreader."""
    print(__version__)
