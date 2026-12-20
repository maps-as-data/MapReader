"""Download the map sheet the recorded notebook loads, into the work dir.

Kept out of the recording on purpose: downloading tiles is slow and depends on
the network, and the clip is about loading/patchifying, not downloading.
"""
import os
import urllib.request
from pathlib import Path

from mapreader import SheetDownloader

content = Path(os.environ["RECORDING_WORK_DIR"]) / "content"
meta = content / "NLS_metadata" / "metadata_OS_One_Inch_GB_WFS_light.json"
maps = content / "maps"

if not meta.exists():
    meta.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/maps-as-data/mapreader-examples/main/"
        "notebooks/geospatial/NLS_metadata/metadata_OS_One_Inch_GB_WFS_light.json",
        meta,
    )

if not list(maps.glob("*.png")):
    my_ts = SheetDownloader(
        metadata_path=str(meta),
        download_url="https://mapseries-tilesets.s3.amazonaws.com/1inch_2nd_ed/{z}/{x}/{y}.png",
    )
    my_ts.query_map_sheets_by_coordinates((-4.33, 55.90))  # Glasgow
    my_ts.get_grid_bb(zoom_level=14)
    my_ts.download_map_sheets_by_queries(path_save=str(maps), force=True)

print(sorted(p.name for p in maps.iterdir()))
