from __future__ import annotations

import io
import os
import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import rasterio.mask
import requests
from bs4 import BeautifulSoup
from piffle.iiif_dataclasses.presentation2 import IIIFPresentation2
from piffle.iiif_dataclasses.presentation3 import (
    GeoreferenceAnnotation3,
    IIIFPresentation3,
)
from piffle.load_iiif import load_iiif_image, load_iiif_presentation
from PIL import Image, ImageDraw
from rasterio import transform
from rasterio.crs import CRS
from rasterio.plot import reshape_as_raster
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely import Polygon
from tqdm.auto import tqdm

# Minimum number of GCPs needed for each polynomial order
_MIN_GCPS_POLYNOMIAL = {1: 3, 2: 6, 3: 10}
_MIN_GCPS_THIN_PLATE_SPLINE = 3


def _get_warp_options(transformation: dict) -> tuple[dict | None, int]:
    """Translate an allmaps transformation into GDAL warp options.

    Parameters
    ----------
    transformation : dict
        The ``transformation`` object from a georeference annotation body.

    Returns
    -------
    tuple[dict | None, int]
        The GDAL warp options (``None`` for a first order polynomial, which is
        handled as an affine transform) and the minimum number of GCPs needed.

    Raises
    ------
    ValueError
        If the transformation type is not supported.
    """
    transformation_type = transformation.get("type")
    options = transformation.get("options") or {}

    if transformation_type == "polynomial":
        order = options.get("order", 1)
        if order not in _MIN_GCPS_POLYNOMIAL:
            raise ValueError(
                f"[ERROR] Polynomial transformations of order {order} are not supported. Only orders 1, 2 and 3 are supported."
            )
        if order == 1:
            return None, _MIN_GCPS_POLYNOMIAL[1]
        return {"MAX_GCP_ORDER": order}, _MIN_GCPS_POLYNOMIAL[order]

    if transformation_type == "thinPlateSpline":
        return {"SRC_METHOD": "GCP_TPS"}, _MIN_GCPS_THIN_PLATE_SPLINE

    raise ValueError(
        f"[ERROR] '{transformation_type}' transformations are not supported. Only polynomial (order 1, 2 or 3) and thinPlateSpline transformations are currently supported."
    )


class IIIFDownloader:
    def __init__(
        self,
        iiif: (
            str
            | IIIFPresentation3
            | IIIFPresentation2
            | list[str | IIIFPresentation3 | IIIFPresentation2]
        ),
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
                iiif_obj = load_iiif_presentation(iiif_obj, iiif_version)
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
        Polynomial (order 1, 2 or 3) and thin plate spline transformations are supported, see the [allmaps documentation](https://allmaps.org/) for more information on the transformation options.
        Helmert and projective transformations are not currently supported.

        First order polynomial transformations are saved with an affine transform.
        All other transformations are warped by GDAL using the annotation's ground control points, so results may differ slightly from those shown in allmaps.

        Raises
        ------
        ValueError
            If the transformation type is not supported or there are too few ground control points for it.
        """
        if isinstance(iiif, str):
            iiif_obj = load_iiif_presentation(iiif, 3)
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

            # Check the transformation is supported
            warp_options, min_gcps = _get_warp_options(
                annot.body.get("transformation", {"type": "polynomial"})
            )
            if len(annot.body["features"]) < min_gcps:
                raise ValueError(
                    f"[ERROR] Annotation '{annot.id}' has {len(annot.body['features'])} ground control points but at least {min_gcps} are needed for its transformation."
                )

            # Get the IIIF Image id
            iiif_image_id = annot.target["source"]["id"]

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

            # z must be set explicitly, otherwise rasterio passes z="None" to GDAL,
            # which breaks GDAL's higher order polynomial and thin plate spline transformers
            gcps = [
                transform.GroundControlPoint(
                    resource_point[1], resource_point[0], gcp_point.x, gcp_point.y, 0.0
                )
                for resource_point, gcp_point in zip(resource_points, gcp_points)
            ]

            # Idenfity annotation bounds
            svg = BeautifulSoup(annot.target["selector"]["value"], "lxml").find("svg")
            points = svg.find("polygon")["points"]
            points = np.array(
                [
                    [int(x), int(y)]
                    for x, y in [point.split(",") for point in points.split()]
                ]
            )  # points are x, y (i.e col, row)

            # (row, col, bands) to (bands, row, col)
            image_array = reshape_as_raster(np.atleast_3d(np.asarray(image)))

            if warp_options is None:
                self._save_affine_tiffs(image_array, gcps, points, path_save, fname)
            else:
                self._save_warped_tiffs(
                    image_array, gcps, points, warp_options, path_save, fname
                )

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

    @staticmethod
    def _save_affine_tiffs(
        image_array: np.ndarray,
        gcps: list[transform.GroundControlPoint],
        points: np.ndarray,
        path_save: str | pathlib.Path,
        fname: str,
    ):
        """Save a georeferenced tiff and a masked tiff using an affine transform
        (i.e. a first order polynomial transformation).

        Parameters
        ----------
        image_array : np.ndarray
            The image as a (bands, row, col) array.
        gcps : list[transform.GroundControlPoint]
            The ground control points.
        points : np.ndarray
            The annotation bounds as (col, row) image coordinates.
        path_save : str | pathlib.Path
            Path to save the images.
        fname : str
            The file name (without extension).
        """
        affine = transform.from_gcps(gcps)
        channels, height, width = image_array.shape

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
            dst.write(image_array)

        # Apply affine transform to annotation bounds
        t = transform.AffineTransformer(affine)
        polygon = Polygon(
            [t.xy(*point[::-1]) for point in points]  # input as row, col (i.e y, x)
        )

        # Mask tiff to annotation bounds
        with rasterio.open(f"{path_save}/{fname}.tif") as tiff_image:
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

        with rasterio.open(f"{path_save}/{fname}_masked.tif", "w", **out_meta) as dst:
            dst.write(masked_image)

    @staticmethod
    def _save_warped_tiffs(
        image_array: np.ndarray,
        gcps: list[transform.GroundControlPoint],
        points: np.ndarray,
        warp_options: dict,
        path_save: str | pathlib.Path,
        fname: str,
    ):
        """Save a georeferenced tiff and a masked tiff by warping the image with
        GDAL using the ground control points (e.g. for higher order polynomial or
        thin plate spline transformations).

        Parameters
        ----------
        image_array : np.ndarray
            The image as a (bands, row, col) array.
        gcps : list[transform.GroundControlPoint]
            The ground control points.
        points : np.ndarray
            The annotation bounds as (col, row) image coordinates.
        warp_options : dict
            GDAL warp options defining the transformation (e.g. ``MAX_GCP_ORDER`` or ``SRC_METHOD``).
        path_save : str | pathlib.Path
            Path to save the images.
        fname : str
            The file name (without extension).
        """
        crs = CRS.from_epsg(4326)
        channels, height, width = image_array.shape

        # Mask in image coordinates before warping since the edges of the
        # annotation bounds are no longer straight lines after warping
        inside = rasterio.features.geometry_mask(
            [Polygon(points)],
            out_shape=(height, width),
            transform=transform.Affine.identity(),
            invert=True,
        )
        masked_array = image_array * inside

        dst_transform, dst_width, dst_height = calculate_default_transform(
            crs, crs, width, height, gcps=gcps, **warp_options
        )
        profile = {
            "driver": "GTiff",
            "height": dst_height,
            "width": dst_width,
            "count": channels,
            "transform": dst_transform,
            "dtype": "uint8",
            "nodata": 0,
            "crs": crs,
        }

        for array, suffix in [(image_array, ""), (masked_array, "_masked")]:
            warped = np.zeros((channels, dst_height, dst_width), dtype="uint8")
            reproject(
                source=array,
                destination=warped,
                gcps=gcps,
                src_crs=crs,
                src_nodata=0,
                dst_transform=dst_transform,
                dst_crs=crs,
                dst_nodata=0,
                resampling=Resampling.bilinear,
                **warp_options,
            )
            with rasterio.open(
                f"{path_save}/{fname}{suffix}.tif", "w", **profile
            ) as dst:
                dst.write(warped)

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
            iiif_obj = load_iiif_presentation(iiif, iiif_version)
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
            if isinstance(iiif_obj, IIIFPresentation3):
                iiif_image_id = annot.target["source"]["id"]
            else:
                iiif_image_id = annot.resource["service"]["id"]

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
                if "selector" in annot.target.keys():
                    # Idenfity annotation bounds
                    svg = BeautifulSoup(annot.target["selector"]["value"], "xml").find(
                        "svg"
                    )
                    points = svg.find("polygon")["points"]
                    points = np.array(
                        [
                            [int(x), int(y)]
                            for x, y in [point.split(",") for point in points.split()]
                        ]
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

    def download_image(iiif, iiif_version, annot):
        image_url = annot.get_image_url()
        image_manifest = load_iiif_image(
            image_url, iiif_version
        )  # TODO: method to get image version

        width = image_manifest.width
        height = image_manifest.height
        tile_width = image_manifest.tiles[0]["width"]
        tile_height = image_manifest.tiles[0].get("height", tile_width)

        image = Image.new("RGB", (width, height))
        for x in np.arange(0, ((width // tile_width) + 1) * tile_width, tile_width):
            for y in np.arange(
                0, ((height // tile_height) + 1) * tile_height, tile_height
            ):
                if x + tile_width > width:
                    x = width - tile_width
                if y + tile_height > height:
                    y = height - tile_height
                response = requests.get(
                    f"{image_url}/{x},{y},{tile_width},{tile_height}/full/0/default.jpg"
                )
                response.raise_for_status()

                tile = Image.open(io.BytesIO(response.content))
                image.paste(tile, (x, y))
        return image
