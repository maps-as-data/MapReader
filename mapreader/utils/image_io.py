from __future__ import annotations

from typing import IO

from PIL import Image

# Pillow picks a decoder from a file's contents, not its name, so without a
# list any of its ~40 decoders can run on an image MapReader is handed
# (including tiles fetched from map and IIIF servers). Limiting decoders to the
# formats MapReader supports keeps the rest of Pillow's parsing code, and the
# vulnerabilities found in it, out of reach.
SUPPORTED_IMAGE_FORMATS = ("PNG", "JPEG", "TIFF")


def open_image(fp: str | bytes | IO[bytes], **kwargs) -> Image.Image:
    """Open an image with Pillow, accepting only PNG, JPEG and TIFF files.

    Parameters
    ----------
    fp : str, bytes or file object
        Path to the image, or a file object, as for :func:`PIL.Image.open`.
    **kwargs
        Passed to :func:`PIL.Image.open`.

    Returns
    -------
    PIL.Image.Image
        The opened image.

    Raises
    ------
    PIL.UnidentifiedImageError
        If the file is not a PNG, JPEG or TIFF image.
    """
    return Image.open(fp, formats=SUPPORTED_IMAGE_FORMATS, **kwargs)
