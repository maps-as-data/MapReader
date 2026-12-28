from __future__ import annotations

import io
import json
import re
import threading
import time

import numpy as np
import pytest
from PIL import Image

from mapreader.annotate.augur import colour_features
from mapreader.annotate.iiif import IIIFImage, image_services

BASE = "https://iiif.example.org/image/map1"


def make_source(width=1000, height=700):
    # a smooth gradient with a few sharp blocks, so stitching errors show up
    x = np.linspace(0, 255, width)[None, :].repeat(height, 0)
    y = np.linspace(0, 255, height)[:, None].repeat(width, 1)
    rgb = np.stack([x, y, (x + y) / 2], axis=2).astype(np.uint8)
    rgb[100:180, 300:420] = [255, 0, 0]
    rgb[500:640, 50:90] = [0, 0, 255]
    return Image.fromarray(rgb)


class Response:
    def __init__(self, status_code, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    def json(self):
        return json.loads(self.content)


class FakeServer:
    """A IIIF Image API server for one image, enforcing maxArea like NLS."""

    def __init__(self, image, version=2, max_area=40_000, tile=128, fail_first=0):
        self.image = image
        self.version = version
        self.max_area = max_area
        self.tile = tile
        self.fail_first = fail_first
        self.urls = []
        self.in_flight = 0
        self.most_in_flight = 0
        self.lock = threading.Lock()

    def info(self):
        tiles = [{"width": self.tile, "scaleFactors": [1, 2, 4, 8]}]
        if self.version == 3:
            return {
                "@context": "http://iiif.io/api/image/3/context.json",
                "id": BASE,
                "type": "ImageService3",
                "profile": "level2",
                "width": self.image.width,
                "height": self.image.height,
                "maxArea": self.max_area,
                "tiles": tiles,
            }
        return {
            "@context": "http://iiif.io/api/image/2/context.json",
            "@id": BASE,
            "width": self.image.width,
            "height": self.image.height,
            "profile": [
                "http://iiif.io/api/image/2/level2.json",
                {"maxArea": self.max_area},
            ],
            "tiles": tiles,
        }

    def get(self, url, timeout=None, headers=None):
        assert headers["User-Agent"].startswith("MapReader/")
        with self.lock:
            self.urls.append(url)
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            time.sleep(0.002)
            return self._answer(url)
        finally:
            with self.lock:
                self.in_flight -= 1

    def _answer(self, url):
        if url == f"{BASE}/info.json":
            return Response(200, json.dumps(self.info()).encode())
        if self.fail_first:
            self.fail_first -= 1
            return Response(429, headers={"Retry-After": "0"})
        match = re.fullmatch(
            rf"{BASE}/(\d+),(\d+),(\d+),(\d+)/([^/]+)/0/default\.jpg", url
        )
        if not match:
            return Response(400)
        x, y, w, h = (int(v) for v in match.groups()[:4])
        size = match.group(5)
        if size in ("full", "max"):
            out = (w, h)
        else:
            sw, sh = size.split(",")
            out = (int(sw), int(sh) if sh else round(h * int(sw) / w))
        if out[0] * out[1] > self.max_area:
            return Response(403)
        region = self.image.crop((x, y, x + w, y + h))
        if out != (w, h):
            region = region.resize(out, Image.LANCZOS)
        buffer = io.BytesIO()
        region.save(buffer, "PNG")  # lossless, so full-size reads can be exact
        return Response(200, buffer.getvalue())


@pytest.fixture
def source():
    return make_source()


@pytest.fixture
def server(source):
    return FakeServer(source)


@pytest.fixture
def iiif(server, tmp_path):
    return IIIFImage(
        f"{BASE}/info.json",
        cache_dir=tmp_path / "cache",
        session=server,
        min_interval=0,
    )


def diff(a, b):
    return np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).mean()


def test_info(iiif):
    assert iiif.size == (1000, 700)
    assert iiif.version == 2
    assert iiif.id == BASE
    assert iiif.max_area == 40_000
    assert iiif.scale_factors == [1, 2, 4, 8]
    # 128 x 128 tiles fit within maxArea
    assert (iiif._piece_width, iiif._piece_height) == (128, 128)


def test_info_version_3(source, tmp_path):
    server = FakeServer(source, version=3)
    iiif = IIIFImage(BASE, cache_dir=tmp_path, session=server, min_interval=0)
    assert iiif.version == 3
    assert iiif.max_area == 40_000
    assert iiif.region_url(0, 0, 10, 10) == f"{BASE}/0,0,10,10/max/0/default.jpg"
    assert iiif.read(0, 0, 300, 200, scale=2).size == (150, 100)


def test_read_full_size_is_exact(iiif, source):
    # a region across several tiles, not aligned to them
    region = iiif.read(250, 90, 300, 220)
    assert region.size == (300, 220)
    assert diff(region, source.crop((250, 90, 550, 310))) == 0


def test_read_scaled(iiif, source):
    img = iiif.read(scale=4)
    assert img.size == (250, 175)
    assert diff(img, source.resize((250, 175), Image.LANCZOS)) < 3


def test_tiles_smaller_than_max_area(source, tmp_path):
    # tiles of 256 x 256 are over maxArea, so smaller pieces are requested
    server = FakeServer(source, tile=256)
    iiif = IIIFImage(BASE, cache_dir=tmp_path, session=server, min_interval=0)
    assert (iiif._piece_width, iiif._piece_height) == (128, 128)
    assert diff(iiif.read(0, 0, 400, 300), source.crop((0, 0, 400, 300))) == 0


def test_overview(iiif, server, source):
    # read at scale factor 2 (500 px), the coarsest still at least 300 px, then resized
    img = iiif.overview(max_size=300)
    assert img.size == (300, 210)
    assert diff(img, source.resize(img.size, Image.LANCZOS)) < 3
    # every request was accepted (none over maxArea): 128 px tiles at scale 2
    tiles = [u for u in server.urls if not u.endswith("info.json")]
    assert len(tiles) == 4 * 3
    assert iiif.scale_for(300) == 4
    # an image smaller than max_size is not enlarged
    assert iiif.overview(max_size=5000).size == (1000, 700)


def test_tiles_are_cached(iiif, server, tmp_path):
    iiif.read(scale=2)
    made = len(server.urls)
    iiif.read(0, 0, 500, 350, scale=2)
    assert len(server.urls) == made
    # and survive a new IIIFImage with the same cache, info.json included
    again = IIIFImage(BASE, cache_dir=tmp_path / "cache", session=server)
    again.read(scale=2)
    assert len(server.urls) == made


def test_throttle_limits_concurrency(source, tmp_path):
    server = FakeServer(source)
    iiif = IIIFImage(
        BASE, cache_dir=tmp_path, session=server, max_concurrent=2, min_interval=0
    )
    iiif.read()
    assert server.most_in_flight <= 2


def test_throttle_spaces_requests(source, tmp_path):
    server = FakeServer(source)
    iiif = IIIFImage(BASE, cache_dir=tmp_path, session=server, min_interval=0.02)
    start = time.monotonic()
    iiif.read(scale=4)  # 4 tiles
    assert time.monotonic() - start >= 3 * 0.02


def test_retries_when_asked_to_wait(source, tmp_path):
    server = FakeServer(source, fail_first=2)
    iiif = IIIFImage(BASE, cache_dir=tmp_path, session=server, min_interval=0)
    assert iiif.read(0, 0, 100, 100).size == (100, 100)


def test_error_names_url(source, tmp_path):
    iiif = IIIFImage(
        BASE, cache_dir=tmp_path, session=FakeServer(source), min_interval=0
    )
    with pytest.raises(Exception, match=r"HTTP 403"):
        iiif._request(f"{BASE}/0,0,1000,700/full/0/default.jpg")
    with pytest.raises(ValueError, match="outside the image"):
        iiif.read(900, 0, 200, 100)


def test_patches(iiif, server, source):
    bounds = [
        (x, y, x + 100, y + 100)
        for y in range(0, 700, 100)
        for x in range(0, 1000, 100)
    ]
    patches = iiif.patches(bounds, size=32, band=200)
    assert len(patches) == 70
    # read at scale 2 (100 px patches stay at least 32 px; 4 would be 25 px)
    assert patches[0].size == (50, 50)
    for b, patch in zip(bounds, patches):
        expected = source.crop(b).resize(patch.size, Image.LANCZOS)
        assert diff(patch, expected) < 4
    # from tiles, not one request per patch
    assert len(server.urls) - 1 < len(bounds)


def test_patches_scale_ignores_edge_slivers(iiif):
    # a thin patch at the right edge must not force reading at full size
    bounds = [(0, 0, 100, 100), (100, 0, 200, 100), (990, 0, 1000, 100)]
    patches = iiif.patches(bounds, size=32)
    assert patches[0].size == (50, 50)
    assert patches[2].size == (5, 50)


class Documents:
    """A session serving fixed JSON documents, and the fake image server."""

    def __init__(self, server, documents):
        self.server = server
        self.documents = documents

    def get(self, url, timeout=None, headers=None):
        if url in self.documents:
            return Response(200, json.dumps(self.documents[url]).encode())
        if url.startswith(BASE) or url.startswith(OTHER):
            return self.server.get(url, timeout=timeout, headers=headers)
        return Response(404)


OTHER = "https://iiif.example.org/image/map2"


def test_image_services(server):
    session = Documents(server, {})
    # an image service, with or without info.json (the fake base URL answers 400)
    assert image_services(f"{BASE}/info.json", session=session) == [(BASE, "")]
    assert image_services(BASE, session=session) == [(BASE, "")]

    manifest_2 = {
        "@context": "http://iiif.io/api/presentation/2/context.json",
        "@type": "sc:Manifest",
        "label": "Atlas",
        "sequences": [
            {
                "canvases": [
                    {
                        "@type": "sc:Canvas",
                        "label": f"Sheet {n}",
                        "images": [
                            {
                                "resource": {
                                    "@type": "dctypes:Image",
                                    "service": {
                                        "@context": "http://iiif.io/api/image/2/context.json",
                                        "@id": service,
                                        "profile": "http://iiif.io/api/image/2/level2.json",
                                    },
                                }
                            }
                        ],
                    }
                    for n, service in [(1, BASE), (2, OTHER), (3, BASE)]
                ]
            }
        ],
    }
    manifest_3 = {
        "@context": "http://iiif.io/api/presentation/3/context.json",
        "type": "Manifest",
        "items": [
            {
                "type": "Canvas",
                "label": {"en": ["Sheet 1"]},
                "items": [
                    {
                        "type": "AnnotationPage",
                        "items": [
                            {
                                "type": "Annotation",
                                "body": {
                                    "type": "Image",
                                    "service": [
                                        {"id": f"{BASE}/", "type": "ImageService3"}
                                    ],
                                },
                            }
                        ],
                    }
                ],
            }
        ],
    }
    allmaps = {
        "type": "AnnotationPage",
        "items": [
            {
                "type": "Annotation",
                "target": {
                    "type": "SpecificResource",
                    "source": {"id": OTHER, "type": "ImageService2"},
                },
            }
        ],
    }
    session = Documents(
        server,
        {"https://m/2": manifest_2, "https://m/3": manifest_3, "https://a": allmaps},
    )
    # in order, without duplicates, with canvas labels
    assert image_services("https://m/2", session=session) == [
        (BASE, "Sheet 1"),
        (OTHER, "Sheet 2"),
    ]
    assert image_services("https://m/3", session=session) == [(BASE, "Sheet 1")]
    assert image_services("https://a", session=session) == [(OTHER, "")]
    with pytest.raises(ValueError, match="not a IIIF"):
        image_services("https://nothing", session=session)


def test_colour_features_from_images(iiif):
    bounds = [(0, 0, 100, 100), (300, 100, 400, 200)]
    features = colour_features(iiif.patches(bounds))
    assert features.shape[0] == 2
    assert not np.allclose(features[0], features[1])


def test_save_region(iiif, source, tmp_path):
    path = tmp_path / "patches" / "patch.png"
    iiif.save_region((300, 100, 420, 180), path)
    assert diff(Image.open(path).convert("RGB"), source.crop((300, 100, 420, 180))) == 0
