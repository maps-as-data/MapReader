from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pathlib
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from mapreader._version import get_versions

USER_AGENT = f"MapReader/{get_versions()['version']} (+https://github.com/maps-as-data/MapReader)"
DEFAULT_TILE = 512
DECODED_PIECES = 16  # about 12 MB of 512 px tiles


class _Throttle:
    """
    Limits requests to one server: at most ``max_concurrent`` at a time and at
    least ``min_interval`` seconds between the start of two requests.
    """

    def __init__(self, max_concurrent: int, min_interval: float):
        self.min_interval = min_interval
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self._next = 0.0

    def __enter__(self):
        self._slots.acquire()
        with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self.min_interval
        if wait > 0:
            time.sleep(wait)
        return self

    def __exit__(self, *exc):
        self._slots.release()


class IIIFImage:
    """
    An image served by a IIIF Image API (version 2 or 3) server, read in tiles
    so that every request stays within the server's limits, with the tiles
    cached on disk and the requests throttled.

    Parameters
    ----------
    url : str
        The image service URL, with or without ``/info.json``.
    cache_dir : str or pathlib.Path or None, optional
        Folder for cached tiles and image descriptions (``info.json``). If None, ``$XDG_CACHE_HOME/mapreader/iiif``
        (by default ``~/.cache/mapreader/iiif``) is used.
    max_concurrent : int, optional
        Most requests to the server at a time, by default 4.
    min_interval : float, optional
        Least time in seconds between the start of two requests, by default
        0.1 (at most 10 requests a second).
    session : requests.Session or None, optional
        Session to make the requests with. If None, a new one is made.
    timeout : float, optional
        Timeout in seconds for each request, by default 60.

    Notes
    -----
    Requests are for the tiles the server advertises in its ``info.json``
    (at its scale factors), so that they can be cached by the server and on
    disk. If a tile would be larger than the server's ``maxArea``,
    ``maxWidth`` or ``maxHeight``, smaller pieces are requested instead.
    """

    def __init__(
        self,
        url: str,
        cache_dir: str | pathlib.Path | None = None,
        max_concurrent: int = 4,
        min_interval: float = 0.1,
        session: requests.Session | None = None,
        timeout: float = 60,
    ):
        if max_concurrent < 1:
            raise ValueError("[ERROR] ``max_concurrent`` must be at least 1.")
        if cache_dir is None:
            cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser(
                "~/.cache"
            )
            cache_dir = os.path.join(cache_home, "mapreader", "iiif")
        self.cache_dir = pathlib.Path(cache_dir)
        self.max_concurrent = max_concurrent
        self.timeout = timeout
        self.session = session if session is not None else requests.Session()
        self._throttle = _Throttle(max_concurrent, min_interval)
        self.requests_made = 0
        # the last few decoded pieces, as neighbouring patches share them
        self._decoded: OrderedDict[str, Image.Image] = OrderedDict()
        self._decoded_lock = threading.Lock()

        url = url.rstrip("/")
        if url.endswith("/info.json"):
            url = url[: -len("/info.json")]
        info_path = (
            self.cache_dir / "info" / (hashlib.sha1(url.encode()).hexdigest() + ".json")
        )
        try:
            info = json.loads(info_path.read_text())
        except (OSError, ValueError):
            info = self._get_json(f"{url}/info.json")
            info_path.parent.mkdir(parents=True, exist_ok=True)
            info_path.write_text(json.dumps(info))
        self._read_info(info, url)

    def _read_info(self, info: dict, url: str) -> None:
        context = info.get("@context", "")
        if isinstance(context, list):
            context = " ".join(str(c) for c in context)
        self.version = 3 if "image/3" in str(context) else 2
        self.id = str(info.get("id") or info.get("@id") or url).rstrip("/")
        try:
            self.width = int(info["width"])
            self.height = int(info["height"])
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(
                f"[ERROR] {url}/info.json has no width and height; is it a IIIF image service?"
            ) from err

        # limits: top level in version 3, in the profile in version 2
        limits = dict(info)
        profile = info.get("profile", [])
        for item in profile if isinstance(profile, list) else [profile]:
            if isinstance(item, dict):
                limits.update(item)
        self.max_area = limits.get("maxArea")
        self.max_width = limits.get("maxWidth")
        self.max_height = limits.get("maxHeight") or self.max_width

        tiles = info.get("tiles") or []
        if tiles:
            self.tile_width = int(tiles[0]["width"])
            self.tile_height = int(tiles[0].get("height", self.tile_width))
            self.scale_factors = sorted(
                int(s) for s in tiles[0].get("scaleFactors", [1])
            )
        else:
            self.tile_width = self.tile_height = DEFAULT_TILE
            largest = max(self.width, self.height)
            self.scale_factors = [
                2**i for i in range(max(1, math.ceil(math.log2(largest / 64)) + 1))
            ]

        # pieces actually requested: tiles, made smaller if the server's limits need it
        self._piece_width, self._piece_height = self.tile_width, self.tile_height
        while not self._within_limits(self._piece_width, self._piece_height):
            self._piece_width = max(1, self._piece_width // 2)
            self._piece_height = max(1, self._piece_height // 2)

    def __repr__(self) -> str:
        return f"IIIFImage({self.id!r}, {self.width} x {self.height})"

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def _within_limits(self, width: int, height: int) -> bool:
        if self.max_area and width * height > self.max_area:
            return False
        if self.max_width and width > self.max_width:
            return False
        if self.max_height and height > self.max_height:
            return False
        return True

    # requests

    def _request(self, url: str) -> requests.Response:
        for attempt in range(4):
            with self._throttle:
                self.requests_made += 1
                response = self.session.get(
                    url, timeout=self.timeout, headers={"User-Agent": USER_AGENT}
                )
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else 2**attempt
                time.sleep(min(wait, 60))
                continue
            break
        if response.status_code >= 400:
            raise requests.HTTPError(
                f"[ERROR] {url} returned HTTP {response.status_code}.",
                response=response,
            )
        return response

    def _get_json(self, url: str) -> dict:
        return self._request(url).json()

    def region_url(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        size: tuple[int, int] | None = None,
    ) -> str:
        """
        Returns the URL of a region of the image.

        Parameters
        ----------
        x, y, width, height : int
            The region, in pixels of the full image.
        size : tuple of int or None, optional
            Size to return the region at. If None, full size.
        """
        if size is None:
            size_part = "max" if self.version == 3 else "full"
        elif self.version == 3:
            size_part = f"{size[0]},{size[1]}"
        else:
            size_part = f"{size[0]},"
        return f"{self.id}/{x},{y},{width},{height}/{size_part}/0/default.jpg"

    def _piece(
        self, x: int, y: int, width: int, height: int, scale: int
    ) -> Image.Image:
        """Fetches one piece of the image (from the cache if there)."""
        size = (math.ceil(width / scale), math.ceil(height / scale))
        url = self.region_url(x, y, width, height, None if scale == 1 else size)
        with self._decoded_lock:
            if url in self._decoded:
                self._decoded.move_to_end(url)
                return self._decoded[url]
        path = self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".img")
        if path.exists():
            content = path.read_bytes()
        else:
            content = self._request(url).content
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(content)
            tmp.replace(path)
        img = Image.open(io.BytesIO(content)).convert("RGB")
        if img.size != size:
            img = img.resize(size, Image.LANCZOS)
        with self._decoded_lock:
            self._decoded[url] = img
            while len(self._decoded) > DECODED_PIECES:
                self._decoded.popitem(last=False)
        return img

    # reading

    def read(
        self,
        x: int = 0,
        y: int = 0,
        width: int | None = None,
        height: int | None = None,
        scale: int = 1,
    ) -> Image.Image:
        """
        Reads a region of the image at a reduced scale, stitched from tiles.

        Parameters
        ----------
        x, y : int, optional
            Top left of the region in pixels of the full image, by default 0.
        width, height : int or None, optional
            Size of the region in pixels of the full image. If None, up to the
            right or bottom edge.
        scale : int, optional
            Scale factor: 1 is full size, 4 a quarter of the width and height.
            By default 1.

        Returns
        -------
        PIL.Image.Image
            The region, about ``width / scale`` by ``height / scale`` pixels.
        """
        width = self.width - x if width is None else width
        height = self.height - y if height is None else height
        if width <= 0 or height <= 0:
            raise ValueError("[ERROR] The region is empty.")
        if x < 0 or y < 0 or x + width > self.width or y + height > self.height:
            raise ValueError(
                f"[ERROR] The region ({x}, {y}, {width}, {height}) is outside the image ({self.width} x {self.height})."
            )

        # the grid of pieces at this scale, in full-size pixels
        step_x, step_y = self._piece_width * scale, self._piece_height * scale
        cols = range(x // step_x, (x + width - 1) // step_x + 1)
        rows = range(y // step_y, (y + height - 1) // step_y + 1)
        origin_x, origin_y = cols[0] * step_x, rows[0] * step_y
        canvas = Image.new(
            "RGB",
            (
                math.ceil(
                    (min(cols[-1] * step_x + step_x, self.width) - origin_x) / scale
                ),
                math.ceil(
                    (min(rows[-1] * step_y + step_y, self.height) - origin_y) / scale
                ),
            ),
        )

        def fetch(cell):
            col, row = cell
            px, py = col * step_x, row * step_y
            pw, ph = min(step_x, self.width - px), min(step_y, self.height - py)
            return cell, self._piece(px, py, pw, ph, scale)

        cells = [(c, r) for r in rows for c in cols]
        if len(cells) == 1:
            pieces = [fetch(cells[0])]
        else:
            with ThreadPoolExecutor(min(self.max_concurrent, len(cells))) as pool:
                pieces = list(pool.map(fetch, cells))
        for (col, row), piece in pieces:
            canvas.paste(
                piece,
                (
                    (col - cols[0]) * self._piece_width,
                    (row - rows[0]) * self._piece_height,
                ),
            )

        left, top = round((x - origin_x) / scale), round((y - origin_y) / scale)
        right = min(canvas.width, left + max(1, round(width / scale)))
        bottom = min(canvas.height, top + max(1, round(height / scale)))
        return canvas.crop((left, top, right, bottom))

    def scale_for(self, max_size: int) -> int:
        """
        Returns the smallest scale factor at which the whole image fits within
        ``max_size`` pixels (the largest one the server offers, if none does).
        """
        for scale in self.scale_factors:
            if math.ceil(max(self.width, self.height) / scale) <= max_size:
                return scale
        return self.scale_factors[-1]

    def overview(self, max_size: int = 2048) -> Image.Image:
        """
        Reads the whole image, reduced to ``max_size`` pixels on its longer side
        (or less, if the image is smaller).

        The image is read at the server's coarsest scale factor that is still
        at least ``max_size`` and then resized down.
        """
        longest = max(self.width, self.height)
        finer = [s for s in self.scale_factors if longest / s >= max_size]
        img = self.read(scale=max(finer) if finer else 1)
        if max(img.size) > max_size:
            factor = max_size / max(img.size)
            img = img.resize(
                (max(1, round(img.width * factor)), max(1, round(img.height * factor))),
                Image.LANCZOS,
            )
        return img

    def patches(
        self,
        bounds: list[tuple[int, int, int, int]],
        size: int = 32,
        band: int = 2048,
    ) -> list[Image.Image]:
        """
        Reads many patches at a reduced size, from tiles rather than one request
        per patch.

        Parameters
        ----------
        bounds : list of tuple
            Patch bounds ``(min_x, min_y, max_x, max_y)`` in pixels of the full
            image.
        size : int, optional
            Least size in pixels of the patches returned (their shorter side),
            by default 32. The image is read at the largest scale factor that
            keeps a typical (median) patch at least this big.
        band : int, optional
            Height in pixels (at the reduced scale) of the strips the image is
            read in, which bounds the memory used. By default 2048.

        Returns
        -------
        list of PIL.Image.Image
            The patches, in the order of ``bounds``.
        """
        if not bounds:
            return []
        # the typical patch, so that thin patches at the edges don't force full size
        sides = sorted(min(x1 - x0, y1 - y0) for x0, y0, x1, y1 in bounds)
        typical = sides[len(sides) // 2]
        fitting = [s for s in self.scale_factors if typical / s >= size]
        scale = max(fitting) if fitting else 1

        order = sorted(range(len(bounds)), key=lambda i: bounds[i][1])
        result: list[Image.Image | None] = [None] * len(bounds)
        start = 0
        while start < len(order):
            # a strip of patches whose combined height stays within the band
            top = bounds[order[start]][1]
            end = start + 1
            bottom = bounds[order[start]][3]
            while end < len(order):
                next_bottom = max(bottom, bounds[order[end]][3])
                if (next_bottom - top) / scale > band:
                    break
                bottom = next_bottom
                end += 1
            group = order[start:end]
            left = min(bounds[i][0] for i in group)
            right = max(bounds[i][2] for i in group)
            strip = self.read(left, top, right - left, bottom - top, scale=scale)
            for i in group:
                x0, y0, x1, y1 = bounds[i]
                result[i] = strip.crop(
                    (
                        round((x0 - left) / scale),
                        round((y0 - top) / scale),
                        round((x1 - left) / scale),
                        round((y1 - top) / scale),
                    )
                )
            start = end
        return result

    def save_region(
        self,
        bounds: tuple[int, int, int, int],
        path: str | pathlib.Path,
    ) -> None:
        """
        Saves a region of the image at full size, e.g. a patch for training.

        Parameters
        ----------
        bounds : tuple of int
            ``(min_x, min_y, max_x, max_y)`` in pixels of the full image.
        path : str or pathlib.Path
            File to save it to.
        """
        x0, y0, x1, y1 = bounds
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.read(x0, y0, x1 - x0, y1 - y0).save(path)


IMAGE_SERVICE_TYPES = {"ImageService1", "ImageService2", "ImageService3", "iiif:Image"}


def _is_image_service(obj: dict) -> bool:
    kind = obj.get("type") or obj.get("@type")
    if kind in IMAGE_SERVICE_TYPES:
        return True
    return "iiif.io/api/image" in str(obj.get("@context", ""))


def _label(value) -> str:
    """A plain string from a IIIF label (a string, or a language map in version 3)."""
    if isinstance(value, dict):
        for texts in value.values():
            if texts:
                return str(texts[0] if isinstance(texts, list) else texts)
        return ""
    if isinstance(value, list):
        return _label(value[0]) if value else ""
    return "" if value is None else str(value)


def image_services(
    url: str,
    session: requests.Session | None = None,
    timeout: float = 60,
) -> list[tuple[str, str]]:
    """
    Finds the IIIF image services behind a URL: an image service itself, a
    IIIF Presentation manifest (version 2 or 3), or any other IIIF JSON that
    refers to image services (e.g. an Allmaps annotation page).

    Parameters
    ----------
    url : str
        The URL.
    session : requests.Session or None, optional
        Session to make the request with. If None, a new one is made.
    timeout : float, optional
        Timeout in seconds, by default 60.

    Returns
    -------
    list of tuple
        ``(service URL, label)`` for each image, in the order found, without
        duplicates. The label is the canvas label, if there is one.
    """
    session = session if session is not None else requests.Session()
    headers = {"User-Agent": USER_AGENT}
    response = session.get(url, timeout=timeout, headers=headers)
    try:
        data = response.json() if response.status_code < 400 else None
    except ValueError:
        data = None
    if data is None and not url.rstrip("/").endswith("info.json"):
        # perhaps an image service whose base URL does not redirect to info.json
        response = session.get(
            url.rstrip("/") + "/info.json", timeout=timeout, headers=headers
        )
        try:
            data = response.json() if response.status_code < 400 else None
        except ValueError:
            data = None
    if not isinstance(data, dict):
        raise ValueError(f"[ERROR] {url} is not a IIIF image service or manifest.")

    if "width" in data and "height" in data and _is_image_service(data):
        service = str(data.get("id") or data.get("@id") or url)
        return [
            (service.removesuffix("/info.json").rstrip("/"), _label(data.get("label")))
        ]

    found: dict[str, str] = {}

    def walk(obj, label: str) -> None:
        if isinstance(obj, list):
            for item in obj:
                walk(item, label)
            return
        if not isinstance(obj, dict):
            return
        kind = obj.get("type") or obj.get("@type")
        if kind in ("Canvas", "sc:Canvas") and "label" in obj:
            label = _label(obj["label"])
        service = obj.get("id") or obj.get("@id")
        typed = kind in IMAGE_SERVICE_TYPES
        described = _is_image_service(obj) and "profile" in obj
        if service and (typed or described):
            found.setdefault(str(service).removesuffix("/info.json").rstrip("/"), label)
            return
        for key, value in obj.items():
            if key not in ("@context", "label", "metadata", "summary", "description"):
                walk(value, label)

    walk(data, "")
    if not found:
        raise ValueError(f"[ERROR] No IIIF image services found in {url}.")
    return list(found.items())
