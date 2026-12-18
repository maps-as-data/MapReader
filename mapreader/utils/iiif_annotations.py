from __future__ import annotations

import json
import pathlib

from shapely import Polygon

ANNO_CONTEXT = "http://www.w3.org/ns/anno.jsonld"


def polygon_to_svg_selector(polygon: Polygon) -> str:
    """Convert a shapely Polygon (in pixel space) to a W3C Web Annotation SVG selector value.

    Parameters
    ----------
    polygon : shapely.Polygon
        The polygon to convert

    Returns
    -------
    str
        SVG representation of the polygon
    """
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in polygon.exterior.coords)
    return f'<svg xmlns="http://www.w3.org/2000/svg"><polygon points="{points}"/></svg>'


def build_web_annotation(
    polygon: Polygon,
    iiif_image_id: str,
    body: dict,
    motivation: str = "supplementing",
    iiif_image_type: str = "ImageService2",
) -> dict:
    """Build a single W3C Web Annotation for a prediction, in pixel space.

    Parameters
    ----------
    polygon : shapely.Polygon
        The polygon to use as the annotation's target selector.
    iiif_image_id : str
        The IIIF Image API service id for the source image.
    body : dict
        The annotation body.
    motivation : str, optional
        The annotation's motivation, by default ``"supplementing"``.
    iiif_image_type : str, optional
        The IIIF Image API service type, by default ``"ImageService2"``.

    Returns
    -------
    dict
    """
    full_body = {"type": "TextualBody", "format": "text/plain", **body}

    return {
        "@context": ANNO_CONTEXT,
        "type": "Annotation",
        "motivation": motivation,
        "body": full_body,
        "target": {
            "type": "SpecificResource",
            "source": {
                "id": iiif_image_id,
                "type": iiif_image_type,
            },
            "selector": {
                "type": "SvgSelector",
                "value": polygon_to_svg_selector(polygon),
            },
        },
    }


def save_web_annotations(
    annotations: list[dict],
    path_save: str | pathlib.Path,
) -> None:
    """Save a list of web annotations to a json file.

    Parameters
    ----------
    annotations : list[dict]
        A list of Web Annotation dictionaries.
    path_save : str | pathlib.Path
        Path to save the JSON file.
    """
    with open(path_save, "w") as f:
        json.dump(annotations, f)
