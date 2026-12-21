from __future__ import annotations

import json
import pathlib
import uuid

from shapely import Polygon

#: The W3C Web Annotation context, which every annotation must include.
ANNO_CONTEXT = "http://www.w3.org/ns/anno.jsonld"

#: The IIIF Presentation API 3 context. It defines the ``supplementing``
#: motivation (used for text spotting) and must be the last item in ``@context``.
IIIF_PRESENTATION_3_CONTEXT = "http://iiif.io/api/presentation/3/context.json"

#: Namespace for the MapReader-specific terms used in annotation bodies.
MAPREADER_NS = "https://mapreader.readthedocs.io/ns#"

#: JSON-LD context for the MapReader-specific terms used in annotation bodies.
MAPREADER_CONTEXT = {
    "@version": 1.1,
    "mapreader": MAPREADER_NS,
    "score": {
        "@id": "mapreader:score",
        "@type": "http://www.w3.org/2001/XMLSchema#double",
    },
    "patch_id": "mapreader:patch_id",
    "line": {"@id": "mapreader:line", "@type": "@json"},
}

#: The full ``@context`` written to MapReader's annotation pages.
#: The IIIF Presentation 3 context must come last, with extensions before it.
ANNOTATION_PAGE_CONTEXT = [
    ANNO_CONTEXT,
    MAPREADER_CONTEXT,
    IIIF_PRESENTATION_3_CONTEXT,
]


def annotation_iri(base_iri: str | None = None, index: int | None = None) -> str:
    """Make an IRI to identify an annotation.

    Parameters
    ----------
    base_iri : str | None, optional
        The IRI the annotation page will be published at.
        If given, the annotation's IRI is ``{base_iri}#annotation-{index}``.
        If ``None`` (the default), a random ``urn:uuid:`` IRI is returned.
    index : int | None, optional
        The annotation's position in the page. Required if ``base_iri`` is given.

    Returns
    -------
    str
        The annotation's IRI.
    """
    if base_iri is None:
        return f"urn:uuid:{uuid.uuid4()}"
    if index is None:
        raise ValueError("[ERROR] `index` is required if `base_iri` is given.")
    _check_base_iri(base_iri)
    return f"{base_iri}#annotation-{index}"


def _check_base_iri(base_iri: str) -> None:
    if "#" in base_iri:
        raise ValueError(
            "[ERROR] `base_iri` must not contain a fragment ('#'), "
            "as one is added to it to identify each annotation."
        )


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
    body: dict | None,
    motivation: str = "supplementing",
    iiif_image_type: str = "ImageService2",
    annotation_id: str | None = None,
    properties: dict | None = None,
) -> dict:
    """Build a single W3C Web Annotation for a prediction, in pixel space.

    The annotation has no ``@context`` of its own, as it is meant to be
    embedded in an annotation page (see :func:`build_annotation_page`).

    Parameters
    ----------
    polygon : shapely.Polygon
        The polygon to use as the annotation's target selector.
    iiif_image_id : str
        The IIIF Image API service id for the source image.
    body : dict | None
        The annotation body, saved as a ``TextualBody``, so it must have a
        ``value``. Apart from the W3C Web Annotation terms, it can contain
        ``score``, ``patch_id`` and ``line``, which are defined in
        :data:`MAPREADER_CONTEXT`. Keys whose value is ``None`` are left out.
        If ``None``, the annotation has no body (e.g. for text detected
        without being recognised).
    motivation : str, optional
        The annotation's motivation, by default ``"supplementing"``.
    iiif_image_type : str, optional
        The IIIF Image API service type, by default ``"ImageService2"``.
    annotation_id : str | None, optional
        The IRI that identifies the annotation. If ``None`` (the default),
        a random ``urn:uuid:`` IRI is used.
    properties : dict | None, optional
        Extra properties (``score``, ``patch_id`` or ``line``) to add to the
        annotation itself, rather than its body. Used when there is no body.
        Keys whose value is ``None`` are left out.

    Returns
    -------
    dict
    """
    annotation = {
        "id": annotation_id if annotation_id is not None else annotation_iri(),
        "type": "Annotation",
        "motivation": motivation,
    }

    if properties is not None:
        annotation.update(_drop_none(properties))

    if body is not None:
        # Leave out empty values (e.g. a text prediction with no line)
        body = _drop_none(body)
        # A TextualBody must have exactly one value (Model §3.2.4)
        if "value" not in body:
            raise ValueError(
                "[ERROR] `body` must have a 'value'. Use `body=None` for an "
                "annotation without a body."
            )
        annotation["body"] = {"type": "TextualBody", "format": "text/plain", **body}

    annotation["target"] = {
        "type": "SpecificResource",
        "source": {
            "id": iiif_image_id,
            "type": iiif_image_type,
        },
        "selector": {
            "type": "SvgSelector",
            "value": polygon_to_svg_selector(polygon),
        },
    }

    return annotation


def _drop_none(d: dict) -> dict:
    return {key: value for key, value in d.items() if value is not None}


def build_annotation_page(
    annotations: list[dict],
    page_id: str | None = None,
) -> dict:
    """Wrap a list of web annotations in a W3C/IIIF ``AnnotationPage``.

    Parameters
    ----------
    annotations : list[dict]
        A list of Web Annotation dictionaries.
    page_id : str | None, optional
        The IRI that identifies the page, ideally the URL it will be published
        at. If ``None`` (the default), a random ``urn:uuid:`` IRI is used.

    Returns
    -------
    dict
    """
    return {
        "@context": ANNOTATION_PAGE_CONTEXT,
        "id": page_id if page_id is not None else annotation_iri(),
        "type": "AnnotationPage",
        "items": annotations,
    }


def save_web_annotations(
    annotations: list[dict],
    path_save: str | pathlib.Path,
    page_id: str | None = None,
) -> None:
    """Save a list of web annotations to a JSON file, as an ``AnnotationPage``.

    Parameters
    ----------
    annotations : list[dict]
        A list of Web Annotation dictionaries.
    path_save : str | pathlib.Path
        Path to save the JSON file.
    page_id : str | None, optional
        The IRI that identifies the page, ideally the URL it will be published
        at. If ``None`` (the default), a random ``urn:uuid:`` IRI is used.
    """
    with open(path_save, "w") as f:
        json.dump(build_annotation_page(annotations, page_id=page_id), f)
