"""
Legacy preprocessing functions.

``preprocess`` and ``preprocess_all`` used to reproject map images to
EPSG:3857, crop their nodata border and resample them with
``gdal_translate``. They depended on ``distutils``, which was removed in
Python 3.12, and are no longer maintained. They are kept here only so that
existing imports fail with a clear message instead of an ``ImportError``.

To reproject, crop or resample GeoTIFFs, use ``rasterio``
(https://rasterio.readthedocs.io/) or GDAL (https://gdal.org/) directly.
"""

from __future__ import annotations

_REMOVED_MSG = (
    "[ERROR] `{name}` is no longer supported and has been removed from MapReader "
    "(see https://github.com/maps-as-data/MapReader/issues/660). "
    "Use rasterio (https://rasterio.readthedocs.io/) or GDAL (https://gdal.org/) "
    "to reproject, crop or resample your images instead."
)


def preprocess_all(*args, **kwargs):
    """
    No longer supported: always raises ``NotImplementedError``.

    Raises
    ------
    NotImplementedError
        Always.
    """
    raise NotImplementedError(_REMOVED_MSG.format(name="preprocess_all"))


def preprocess(*args, **kwargs):
    """
    No longer supported: always raises ``NotImplementedError``.

    Raises
    ------
    NotImplementedError
        Always.
    """
    raise NotImplementedError(_REMOVED_MSG.format(name="preprocess"))
