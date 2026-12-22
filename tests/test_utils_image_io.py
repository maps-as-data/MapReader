from __future__ import annotations

import io

import pytest
from PIL import Image, UnidentifiedImageError

from mapreader.load.images import MapImages
from mapreader.utils.image_io import SUPPORTED_IMAGE_FORMATS, open_image


def _encode(fmt: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color=(255, 0, 0)).save(buffer, fmt)
    return buffer.getvalue()


@pytest.mark.parametrize("fmt", SUPPORTED_IMAGE_FORMATS)
def test_open_image_supported(fmt, tmp_path):
    path = tmp_path / f"image.{fmt.lower()}"
    path.write_bytes(_encode(fmt))
    img = open_image(path)
    assert img.format == fmt
    assert img.size == (4, 4)


@pytest.mark.parametrize("fmt", SUPPORTED_IMAGE_FORMATS)
def test_open_image_supported_file_object(fmt):
    img = open_image(io.BytesIO(_encode(fmt)))
    assert img.format == fmt


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "WEBP"])
def test_open_image_rejects_other_formats(fmt, tmp_path):
    path = tmp_path / "image.bin"
    path.write_bytes(_encode(fmt))
    # Pillow itself can read these
    assert Image.open(path).format == fmt
    with pytest.raises(UnidentifiedImageError):
        open_image(path)


def test_open_image_rejects_disguised_file(tmp_path):
    # Pillow detects formats from contents, so the extension must not matter
    path = tmp_path / "image.png"
    path.write_bytes(_encode("GIF"))
    with pytest.raises(UnidentifiedImageError):
        open_image(path)


def test_map_images_rejects_disguised_file(tmp_path):
    path = tmp_path / "map.png"
    path.write_bytes(_encode("BMP"))
    with pytest.raises(UnidentifiedImageError, match="is not an image file"):
        MapImages(str(path))
