from __future__ import annotations

import json

import pytest
from shapely import box

from mapreader.utils.iiif_annotations import (
    ANNO_CONTEXT,
    IIIF_PRESENTATION_3_CONTEXT,
    MAPREADER_CONTEXT,
    annotation_iri,
    build_annotation_page,
    build_web_annotation,
    save_web_annotations,
)

IMAGE_ID = "https://example.com/iiif/2/map"


@pytest.fixture
def annotation():
    return build_web_annotation(
        polygon=box(0, 0, 10, 20),
        iiif_image_id=IMAGE_ID,
        body={"value": "London", "score": 0.9, "patch_id": "patch-0", "line": None},
    )


def test_annotation_iri_uuid():
    iri = annotation_iri()
    assert iri.startswith("urn:uuid:")
    assert annotation_iri() != iri


def test_annotation_iri_base_iri():
    assert (
        annotation_iri("https://example.org/preds.json", 3)
        == "https://example.org/preds.json#annotation-3"
    )


def test_annotation_iri_errors():
    with pytest.raises(ValueError, match="index"):
        annotation_iri("https://example.org/preds.json")
    with pytest.raises(ValueError, match="fragment"):
        annotation_iri("https://example.org/preds.json#page", 0)


def test_build_web_annotation(annotation):
    # Model §3.1: exactly one IRI id, type Annotation
    assert annotation["id"].startswith("urn:uuid:")
    assert annotation["type"] == "Annotation"
    assert annotation["motivation"] == "supplementing"
    # embedded in a page, so no @context of its own
    assert "@context" not in annotation
    assert annotation["body"] == {
        "type": "TextualBody",
        "format": "text/plain",
        "value": "London",
        "score": 0.9,
        "patch_id": "patch-0",
    }
    target = annotation["target"]
    assert target["type"] == "SpecificResource"
    assert target["source"] == {"id": IMAGE_ID, "type": "ImageService2"}
    assert target["selector"]["type"] == "SvgSelector"
    assert "<polygon points=" in target["selector"]["value"]


def test_build_web_annotation_id():
    annotation = build_web_annotation(
        polygon=box(0, 0, 1, 1),
        iiif_image_id=IMAGE_ID,
        body={"value": "a"},
        motivation="classifying",
        annotation_id="https://example.org/a#annotation-0",
    )
    assert annotation["id"] == "https://example.org/a#annotation-0"
    assert annotation["motivation"] == "classifying"


def test_build_annotation_page(annotation):
    page = build_annotation_page([annotation])
    assert page["type"] == "AnnotationPage"
    assert page["id"].startswith("urn:uuid:")
    assert page["items"] == [annotation]
    # W3C context must be included, IIIF Presentation 3 context must be last
    assert page["@context"] == [
        ANNO_CONTEXT,
        MAPREADER_CONTEXT,
        IIIF_PRESENTATION_3_CONTEXT,
    ]


def test_mapreader_context_defines_body_extensions():
    annotation = build_web_annotation(
        polygon=box(0, 0, 1, 1),
        iiif_image_id=IMAGE_ID,
        body={"value": "a", "score": 1.0, "patch_id": "p", "line": [[0, 0], [1, 1]]},
    )
    extension_terms = set(annotation["body"]) - {"type", "format", "value"}
    assert extension_terms == {"score", "patch_id", "line"}
    assert extension_terms <= set(MAPREADER_CONTEXT)


def test_save_web_annotations(annotation, tmp_path):
    path = tmp_path / "annotations.json"
    save_web_annotations([annotation], path, page_id="https://example.org/a.json")
    with open(path) as f:
        page = json.load(f)
    assert page["id"] == "https://example.org/a.json"
    assert page["type"] == "AnnotationPage"
    assert page["items"] == [annotation]


def test_build_web_annotation_no_body():
    annotation = build_web_annotation(
        polygon=box(0, 0, 1, 1),
        iiif_image_id=IMAGE_ID,
        body=None,
        motivation="highlighting",
        properties={"score": 0.8, "patch_id": "patch-0", "line": None},
    )
    assert "body" not in annotation
    assert annotation["motivation"] == "highlighting"
    assert annotation["score"] == 0.8
    assert annotation["patch_id"] == "patch-0"
    assert "line" not in annotation


def test_build_web_annotation_body_without_value_error():
    # A TextualBody must have exactly one value
    with pytest.raises(ValueError, match="value"):
        build_web_annotation(
            polygon=box(0, 0, 1, 1),
            iiif_image_id=IMAGE_ID,
            body={"value": None, "score": 0.8},
        )
