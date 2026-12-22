from __future__ import annotations

import io
import os
import pathlib
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
import requests
from bs4 import BeautifulSoup
from piffle.iiif_dataclasses import MANIFEST2_CLASSES, MANIFEST3_CLASSES
from piffle.iiif_dataclasses.image2 import Image2
from piffle.iiif_dataclasses.image3 import Image3
from piffle.iiif_dataclasses.presentation2 import Annotation2, IIIFPresentation2
from piffle.iiif_dataclasses.presentation3 import (
    GeoreferenceAnnotation3,
    IIIFPresentation3,
)
from piffle.load_iiif import (
    UnknownClassError,
    load_iiif_image,
    load_iiif_presentation,
)
from piffle.utils import get_manifest
from PIL import Image, ImageDraw
from rasterio import transform
from rasterio.plot import reshape_as_raster
from shapely import Polygon
from tqdm.auto import tqdm

# The size keyword for "the whole region at full resolution" changed between
# IIIF Image API versions: v2 uses `full` and v3 uses `max`. Strict v3 servers
# reject `full` with 400 Bad Request.
IIIF_IMAGE_SIZE_KEYWORDS = {2: "full", 3: "max"}


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def get_image_api_version(image_info, default: int | float | str | None = None) -> int:
    """Get the IIIF Image API major version (2 or 3) of an image service.

    The version is read from the image service's ``info.json``: first its
    ``@context``, then its ``type`` (``ImageService3`` or ``ImageService2``),
    then its ``profile``.

    Parameters
    ----------
    image_info : object
        The loaded image service ``info.json`` (e.g. a piffle ``Image3`` or
        ``Image2`` object, or a dict).
    default : int | float | str | None
        The version to use if it cannot be read from ``image_info``.

    Returns
    -------
    int
        The major version of the IIIF Image API, 2 or 3.

    Raises
    ------
    ValueError
        If the version cannot be read from ``image_info`` and no valid
        ``default`` is given.
    """

    def get(field):
        if isinstance(image_info, dict):
            return image_info.get(field, image_info.get(f"@{field}"))
        return getattr(image_info, field, None)

    for context in _as_list(get("context")):
        if isinstance(context, str):
            if "iiif.io/api/image/3" in context:
                return 3
            if "iiif.io/api/image/2" in context:
                return 2

    for type_ in _as_list(get("type")):
        if type_ == "ImageService3":
            return 3
        if type_ == "ImageService2":
            return 2

    for profile in _as_list(get("profile")):
        if isinstance(profile, str):
            if "iiif.io/api/image/3" in profile:
                return 3
            if "iiif.io/api/image/2" in profile:
                return 2

    if default is not None:
        try:
            version = int(float(default))
        except (TypeError, ValueError):
            version = None
        if version in IIIF_IMAGE_SIZE_KEYWORDS:
            return version

    raise ValueError(
        "[ERROR] Could not identify the IIIF Image API version of the image service."
    )


# Tile size to use when an image service's info.json does not list `tiles`
# (which is optional in IIIF Image API 2 and 3).
DEFAULT_TILE_SIZE = 1024


def get_tile_size(image_info) -> tuple[int, int]:
    """Get the tile width and height to request from an image service.

    Uses the first entry of the image service's ``tiles``. If ``tiles`` is
    missing or empty, falls back to ``DEFAULT_TILE_SIZE``, made smaller if
    needed to respect the service's ``maxWidth``, ``maxHeight`` and
    ``maxArea``.

    Parameters
    ----------
    image_info : object
        The loaded image service ``info.json`` (e.g. a piffle ``Image3`` or
        ``Image2`` object).

    Returns
    -------
    tuple[int, int]
        The tile width and height, in pixels.
    """
    tiles = getattr(image_info, "tiles", None)
    if tiles:
        tile = tiles[0]
        if isinstance(tile, dict) and tile.get("width"):
            tile_width = int(tile["width"])
            tile_height = int(tile.get("height") or tile_width)
            return tile_width, tile_height

    tile_width = tile_height = DEFAULT_TILE_SIZE

    max_width = getattr(image_info, "maxWidth", None)
    max_height = getattr(image_info, "maxHeight", None)
    max_area = getattr(image_info, "maxArea", None)
    if max_width:
        tile_width = min(tile_width, int(max_width))
        # IIIF: if maxWidth is given without maxHeight, maxHeight = maxWidth
        tile_height = min(tile_height, int(max_height or max_width))
    elif max_height:
        tile_height = min(tile_height, int(max_height))
    if max_area:
        side = max(1, int(max_area**0.5))
        tile_width = min(tile_width, side)
        tile_height = min(tile_height, side)

    return tile_width, tile_height


def _is_url(id: str) -> bool:
    return id.startswith(("http://", "https://"))


# piffle's loaders try to open every id as a local file before requesting it. On
# Windows, opening a URL raises OSError instead of the FileNotFoundError that
# piffle expects, so the two functions below request URLs directly.


def _load_presentation(id: str, version: int | float | str = "infer"):
    """Load a IIIF presentation json from a URL or a local file."""
    if not _is_url(id):
        return load_iiif_presentation(id, version)

    if version == "infer":
        classes = MANIFEST2_CLASSES | MANIFEST3_CLASSES
    elif str(version) in ["3", "3.0"]:
        classes = MANIFEST3_CLASSES
    elif str(version) in ["2", "2.0", "2.1"]:
        classes = MANIFEST2_CLASSES
    else:
        raise ValueError(f"[ERROR] Presentation version {version} not supported.")

    manifest = get_manifest(id)
    if manifest["type"] not in classes:
        raise UnknownClassError(
            f"[ERROR] Class {manifest['type']} not found in IIIF Presentation {version}"
        )
    return classes[manifest["type"]](**manifest)


def _load_image_info(image_url: str, version: int | float | str):
    """Load the ``info.json`` of an image service from its base URI."""
    if not _is_url(image_url):
        return load_iiif_image(image_url, version)

    # Servers must answer at {id}/info.json. Redirecting from {id} is optional.
    info = get_manifest(f"{image_url}/info.json")
    image_class = {2: Image2, 3: Image3}[get_image_api_version(info, default=version)]
    return image_class(**info)


def _get_service_id(service) -> str | None:
    """Get the id of the newest IIIF Image API service in a ``service`` field.

    ``service`` can be one service or a list of services.
    """
    services = [s for s in _as_list(service) if isinstance(s, dict) and s.get("id")]
    if len(services) == 1:
        return services[0]["id"]

    versions = {}
    for s in services:
        try:
            versions.setdefault(get_image_api_version(s), s["id"])
        except ValueError:  # not an image service, e.g. an authentication service
            continue
    return versions[max(versions)] if versions else None


def _targets_image(annot) -> bool:
    """Whether a Presentation 3 annotation targets an image, not a canvas."""
    if not isinstance(annot.target, dict):
        return False
    source = annot.target.get("source")
    if isinstance(source, dict):
        return bool(source.get("id")) and source.get("type") != "Canvas"
    # A plain string can be either. The body of a painting annotation is placed on
    # a canvas, but otherwise (e.g. georeferencing) the source is the image.
    return isinstance(source, str) and annot.motivation != "painting"


def get_image_id(annot) -> str:
    """Get the id (base URI) of the image service an annotation refers to.

    Parameters
    ----------
    annot : Annotation2 | Annotation3
        For Presentation 2, the image service is read from ``resource``. For
        Presentation 3, it is read from the ``source`` of ``target`` if that is an
        image (e.g. georeference annotations), or else from ``body`` (e.g.
        painting annotations, which target a canvas).

    Returns
    -------
    str
        The id of the image service.

    Raises
    ------
    ValueError
        If the annotation does not refer to an image service.
    """
    if isinstance(annot, Annotation2):
        contents = _as_list(annot.resource)
    elif _targets_image(annot):
        source = annot.target["source"]
        return source if isinstance(source, str) else source["id"]
    else:
        contents = _as_list(annot.body)

    for content in contents:
        if isinstance(content, dict):
            image_id = _get_service_id(content.get("service"))
            if image_id is not None:
                return image_id

    raise ValueError(
        f"[ERROR] Could not find a IIIF image service in annotation '{annot.id}'."
    )


def parse_svg_points(points: str) -> np.ndarray:
    """Parse the ``points`` of an SVG polygon, rounded to whole pixels.

    Parameters
    ----------
    points : str
        The points, e.g. ``"0,0 10.5,0 10.5,20"``. SVG allows decimals, and any
        mix of commas and spaces between the numbers.

    Returns
    -------
    np.ndarray
        Array of x, y (i.e. col, row) points, with shape (n_points, 2).
    """
    coords = [float(coord) for coord in re.split(r"[\s,]+", points.strip(" \t\r\n,"))]
    return np.array(coords).reshape(-1, 2).round().astype(int)


class IIIFDownloader:
    def __init__(
        self,
        iiif: str
        | IIIFPresentation3
        | IIIFPresentation2
        | list[str | IIIFPresentation3 | IIIFPresentation2],
        iiif_versions: int | float | str | list[int | float | str] = "infer",
        iiif_uris: str | list[str] | None = None,
    ):
        """A class to download images from IIIF presentation jsons.

        Parameters
        ----------
        iiif : str | IIIFPresentation3 | IIIFPresentation2 | list[str  |  IIIFPresentation3  |  IIIFPresentation2]
            The IIIF url or IIIF presentation API object(s) containing the maps to download
        iiif_versions : int | float | str | list[int | float | str] | None
            The IIIF version(s) of the IIIF object(s). Set to "infer" to infer the IIIF version or if `iiif` is/are already IIIF object(s). Default is "infer".
        iiif_uris : str | list[str] | None
            The URI(s) of the IIIF object(s), needed if the IIIF object is missing an 'id' field. Default is None.

            If only one IIIF object is missing an `id`, create a list with None values for the other objects.
            e.g. iiif_uri=[None, "https://example.com/iiif/manifest.json", None]
        """
        if not isinstance(iiif, list):
            iiif = [iiif]
        if iiif_versions == "infer":
            iiif_versions = ["infer"] * len(iiif)
        if not isinstance(iiif_versions, list):
            iiif_versions = [iiif_versions]
        if len(iiif) != len(iiif_versions):
            raise ValueError(
                "[ERROR] Length of `iiif` must match length of `iiif_versions`."
            )

        iiif_objs = []
        for iiif_obj, iiif_version in zip(iiif, iiif_versions):
            if isinstance(iiif_obj, str):
                iiif_obj = _load_presentation(iiif_obj, iiif_version)
            if isinstance(iiif_obj, (IIIFPresentation3, IIIFPresentation2)):
                iiif_objs.append(iiif_obj)
            else:
                raise ValueError("[ERROR] Each `iiif` must be a string or IIIF object.")

        if iiif_uris is None:
            iiif_uris = [None] * len(iiif_objs)
        if not isinstance(iiif_uris, list):
            iiif_uris = [iiif_uris]
        if len(iiif_uris) != len(iiif_objs):
            raise ValueError(
                "[ERROR] Length of `iiif_uris` must match length of `iiif`."
            )

        for iiif_obj, iiif_uri in zip(iiif_objs, iiif_uris):
            if not hasattr(iiif_obj, "id"):
                if iiif_uri is not None:
                    iiif_obj.id = iiif_uri
                else:
                    raise ValueError(
                        "[ERROR] One of your IIIF objects is missing an 'id' field so we cannot identify it's URL. Please pass the `iiif_uris` argument."
                    )

        self.iiif = iiif_objs

    def save_georeferenced_maps(
        self,
        path_save: str | pathlib.Path = "maps",
    ):
        """Save georefereced maps from a IIIF presentation 3 json as tiffs.

        Parameters
        ----------
        path_save : str | pathlib.Path
            Path to save the images

        Notes
        -----
        Calls the `save_georeferenced_map` method for each IIIF object.
        """
        for iiif in self.iiif:
            self.save_georeferenced_map(iiif, path_save=path_save)

    def save_georeferenced_map(
        self,
        iiif: str | IIIFPresentation3,
        path_save: str | pathlib.Path = "maps",
        iiif_uri: str = None,
    ):
        """Save a single georefereced map from a IIIF presentation 3 json as a tiff.

        Parameters
        ----------
        iiif : str | dict | IIIFPresentation3
            the IIIF url or IIIF presentation API object containing the map(s)
        path_save : str | pathlib.Path
            Path to save the images
        iiif_uri : str
            The URI of the IIIF object, needed if the IIIF object is missing an 'id' field.

        Notes
        -----
        Only first order polynomial transformations are currently supported, see the [allmaps documentation](https://allmaps.org/) for more information on the transformation options.

        Raises
        ------
        ValueError
            Only first order polynomial transformations are currently supported.
        """
        if isinstance(iiif, str):
            iiif_obj = _load_presentation(iiif, 3)
        elif isinstance(iiif, IIIFPresentation3):
            iiif_obj = iiif
        else:
            raise ValueError("[ERROR] `iiif` must be a string or IIIF3 object.")

        if not hasattr(iiif_obj, "id"):
            if iiif_uri is not None:
                iiif_obj.id = iiif_uri
            else:
                raise ValueError(
                    "[ERROR] IIIF object is missing an 'id' field so we cannot identify its URI. Please manually pass the `iiif_uri` argument."
                )
        iiif_uri = iiif_obj.id

        metadata_cols = ["name", "id", "iiif_uri", "iiif_image_id"]
        for annot in tqdm(iiif_obj.collect_annotations()):
            if not isinstance(annot, GeoreferenceAnnotation3):
                print(
                    f"[WARNING] Skipping annotation '{annot.id}' as it is not a georeference annotation."
                )
                continue

            # Check we are working with first order polynomial transformation (i.e. affine)
            if (annot.body["transformation"]["type"] != "polynomial") or (
                annot.body["transformation"]["options"]["order"] != 1
            ):
                raise ValueError(
                    "[ERROR] Only first order polynomial transformations are currently supported"
                )

            # Get the IIIF Image id
            iiif_image_id = get_image_id(annot)

            # Get filename
            # host, prefix, identifier
            id = iiif_image_id if annot.id is None else annot.id
            fname = ".".join(id.removeprefix("https://").split("/")[2:])

            if not os.path.exists(path_save):
                os.makedirs(path_save, exist_ok=True)
            if os.path.exists(f"{path_save}/{fname}.tif"):
                print(f"[INFO] '{fname}' already exists. Skipping download.")
                continue

            # Download image
            image = self.download_image(3, annot)

            # Get GCPs
            features = gpd.GeoDataFrame.from_features(
                annot.body["features"], crs="WGS84"
            )
            resource_points = features[
                "resourceCoords"
            ].to_list()  # in image coordinates
            gcp_points = features["geometry"].to_list()  # in WGS84

            # resource points are x, y (i.e col, row)
            # gcp points are lon, lat (i.e x, y)

            # Create affine transform
            affine = transform.from_gcps(
                [
                    transform.GroundControlPoint(
                        resource_point[1], resource_point[0], gcp_point.x, gcp_point.y
                    )
                    for resource_point, gcp_point in zip(resource_points, gcp_points)
                ]
            )

            # Idenfity annotation bounds
            svg = BeautifulSoup(annot.target["selector"]["value"], "lxml").find("svg")
            points = parse_svg_points(
                svg.find("polygon")["points"]
            )  # points are x, y (i.e col, row)

            # Apply affine transform to annotation bounds
            t = transform.AffineTransformer(affine)
            x1, y1 = t.xy(*points[1][::-1])  # input as row, col (i.e y, x)
            x0, y0 = t.xy(*points[0][::-1])
            x2, y2 = t.xy(*points[2][::-1])
            x3, y3 = t.xy(*points[3][::-1])

            # Save tiff
            height, width, channels = image.height, image.width, len(image.getbands())

            with rasterio.open(
                f"{path_save}/{fname}.tif",
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=channels,
                transform=affine,
                dtype="uint8",
                nodata=0,
                crs="WGS84",
            ) as dst:
                array = reshape_as_raster(
                    image
                )  # (row, col, bands) to (bands, row, col)
                dst.write(array)

            # Mask tiff to annotation bounds
            tiff_image = rasterio.open(f"{path_save}/{fname}.tif")

            polygon = Polygon([(x0, y0), (x1, y1), (x2, y2), (x3, y3)])
            masked_image, out_transform = rasterio.mask.mask(
                tiff_image, [polygon], crop=False
            )
            out_meta = tiff_image.meta.copy()

            out_meta.update(
                {
                    "driver": "GTiff",
                    "height": masked_image.shape[1],
                    "width": masked_image.shape[2],
                    "transform": out_transform,
                }
            )

            with rasterio.open(
                f"{path_save}/{fname}_masked.tif", "w", **out_meta
            ) as dst:
                dst.write(masked_image)

            metadata_dict = {
                "name": f"{fname}_masked.tif",
                "id": fname,
                "iiif_uri": iiif_obj.id,
                "iiif_image_id": iiif_image_id,
            }
            new_metadata_df = pd.DataFrame.from_dict(metadata_dict, orient="index").T

            metadata_path = f"{path_save}/metadata.csv"
            if os.path.exists(metadata_path):
                existing_metadata_df = pd.read_csv(metadata_path, index_col=0)
                metadata_df = pd.concat(
                    [existing_metadata_df, new_metadata_df], ignore_index=True
                )
                metadata_df = metadata_df.loc[
                    metadata_df.astype(str).drop_duplicates(subset=metadata_cols).index
                ]
            else:
                metadata_df = new_metadata_df

            metadata_df.to_csv(metadata_path)

    def save_maps(
        self,
        path_save: str | pathlib.Path = "maps",
    ):
        """Save maps from a IIIF presentation json as pngs.

        Parameters
        ----------
        path_save : str | pathlib.Path
            Path to save the images

        Notes
        -----
        Calls the `save_map` method for each IIIF object.
        """
        for iiif in self.iiif:
            self.save_map(iiif, path_save=path_save)

    def save_map(
        self,
        iiif: str | IIIFPresentation3 | IIIFPresentation2,
        iiif_version: int | float | str = 3,
        path_save: str | pathlib.Path = "maps",
        iiif_uri: str = None,
    ):
        """Save a single map from a IIIF presentation json as a png.

        Parameters
        ----------
        iiif : str | dict | IIIFPresentation3 | IIIFPresentation2
            the IIIF url or IIIF presentation API object containing the map(s)
        iiif_version : int | float | str
            The IIIF version, ignored if iiif is already a IIIF object
        path_save : str | pathlib.Path
            Path to save the images
        iiif_uri : str
            The URI of the IIIF object, needed if the IIIF object is missing an 'id' field.
        """
        if isinstance(iiif, str):
            iiif_obj = _load_presentation(iiif, iiif_version)
        elif isinstance(iiif, (IIIFPresentation3, IIIFPresentation2)):
            iiif_obj = iiif
        else:
            raise ValueError("`iiif` must be a string or IIIF object.")

        if not hasattr(iiif_obj, "id"):
            if iiif_uri is not None:
                iiif_obj.id = iiif_uri
            else:
                raise ValueError(
                    "[ERROR] IIIF object is missing an 'id' field so we cannot identify its URL. Please manually pass the `iiif_url` argument."
                )
        iiif_uri = iiif_obj.id

        metadata_cols = ["filename", "iiif_uri", "iiif_image_id"]
        for annot in tqdm(iiif_obj.collect_annotations()):
            # Get the IIIF Image id
            iiif_image_id = get_image_id(annot)

            # Get filename
            # host, prefix, identifier
            id = iiif_image_id if annot.id is None else annot.id
            fname = ".".join(id.removeprefix("https://").split("/")[2:])

            if not os.path.exists(path_save):
                os.makedirs(path_save, exist_ok=True)
            if os.path.exists(f"{path_save}/{fname}.png"):
                print(f"[INFO] '{fname}' already exists. Skipping download.")
                continue

            metadata_dict = {
                "filename": fname,
                "iiif_uri": iiif_obj.id,
                "iiif_image_id": iiif_image_id,
            }

            # Download image
            image = self.download_image(iiif_version, annot)
            image.save(f"{path_save}/{fname}.png")

            if isinstance(iiif_obj, IIIFPresentation3):
                # A selector on a canvas is not in image coordinates
                if _targets_image(annot) and "selector" in annot.target:
                    # Idenfity annotation bounds
                    svg = BeautifulSoup(annot.target["selector"]["value"], "xml").find(
                        "svg"
                    )
                    points = parse_svg_points(
                        svg.find("polygon")["points"]
                    )  # points are x, y (i.e col, row)

                    # -- Mask image to annotation bounds
                    # Convert to numpy array
                    image_array = np.array(image)

                    # Create mask
                    polygon = Polygon(points)
                    mask_image = Image.new(
                        "L", (image_array.shape[1], image_array.shape[0]), 0
                    )
                    ImageDraw.Draw(mask_image).polygon(
                        polygon.exterior.coords, outline=1, fill=1
                    )
                    mask = np.array(mask_image)

                    # Apply mask
                    image_array = image_array * mask[:, :, None]

                    masked_image = Image.fromarray(image_array)
                    masked_image.save(f"{path_save}/{fname}_masked.png")

            new_metadata_df = pd.DataFrame.from_dict(metadata_dict, orient="index").T

            metadata_path = f"{path_save}/metadata.csv"
            if os.path.exists(metadata_path):
                existing_metadata_df = pd.read_csv(metadata_path, index_col=0)
                metadata_df = pd.concat(
                    [existing_metadata_df, new_metadata_df], ignore_index=True
                )
                metadata_df = metadata_df.loc[
                    metadata_df.astype(str).drop_duplicates(subset=metadata_cols).index
                ]
            else:
                metadata_df = new_metadata_df

            metadata_df.to_csv(metadata_path)

    def download_image(self, iiif_version, annot):
        """Download the full image targeted by an annotation, tile by tile.

        Parameters
        ----------
        iiif_version : int | float | str
            Fallback IIIF Image API version, used only if the version cannot
            be read from the image service's ``info.json``.
        annot : object
            The annotation whose image should be downloaded.

        Returns
        -------
        PIL.Image.Image
            The downloaded image.
        """
        image_url = get_image_id(annot).rstrip("/").removesuffix("/info.json")
        image_manifest = _load_image_info(image_url, iiif_version)
        image_api_version = get_image_api_version(image_manifest, default=iiif_version)
        size = IIIF_IMAGE_SIZE_KEYWORDS[image_api_version]

        width = int(image_manifest.width)
        height = int(image_manifest.height)
        tile_width, tile_height = get_tile_size(image_manifest)

        image = Image.new("RGB", (width, height))
        # Tiles at the right and bottom edges are cut down to fit the image, so
        # every region stays inside it (no negative offsets for small images).
        for x in range(0, width, tile_width):
            w = min(tile_width, width - x)
            for y in range(0, height, tile_height):
                h = min(tile_height, height - y)
                response = requests.get(
                    f"{image_url}/{x},{y},{w},{h}/{size}/0/default.jpg"
                )
                response.raise_for_status()

                tile = Image.open(io.BytesIO(response.content))
                image.paste(tile, (x, y))
        return image
