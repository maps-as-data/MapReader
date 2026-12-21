"""Benchmark loading and patchifying large map images (issue #632).

Compares MapReader's current Pillow-based approach with pyvips and a few
alternatives. Each (method, image) pair runs in a fresh subprocess so peak
memory (max RSS) is measured cleanly.

Usage:
    python benchmarks/load_patchify.py --maps-dir DIR --work-dir DIR [--patch-size 100] [--repeats 3]

Patchify mimics ``MapImages._patchify_by_pixel``: non-overlapping patches,
right/bottom edge patches padded with zeros to full size, saved as PNG.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------
# Methods. Each takes (src, out_dir, patch_size) and returns number of patches
# (or for "load" methods, the image shape).
# --------------------------------------------------------------------------


def _grid(width, height, ps):
    for x in range(0, width, ps):
        for y in range(0, height, ps):
            yield x, y, min(x + ps, width), min(y + ps, height)


def _name(x, y, mx, my):
    return f"patch-{x}-{y}-{mx}-{my}.png"


# ---- load only -----------------------------------------------------------


def load_pillow_header(src, *_):
    from PIL import Image

    img = Image.open(src)
    return [img.height, img.width, len(img.getbands())]


def load_pyvips_header(src, *_):
    import pyvips

    img = pyvips.Image.new_from_file(src)
    return [img.height, img.width, img.bands]


def load_pillow_full(src, *_):
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(src))
    return list(a.shape)


def load_pyvips_full(src, *_):
    import pyvips

    a = pyvips.Image.new_from_file(src, access="sequential").numpy()
    return list(a.shape)


def load_opencv_full(src, *_):
    import cv2

    a = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    return list(a.shape)


def load_rasterio_full(src, *_):
    import rasterio

    with rasterio.open(src) as ds:
        a = ds.read()
    return list(a.shape)


# ---- patchify ------------------------------------------------------------


def patchify_pillow(src, out, ps):
    """Current MapReader approach (crop + ImageOps.pad + save)."""
    from PIL import Image, ImageOps

    img = Image.open(src)
    w, h = img.width, img.height
    n = 0
    for x, y, mx, my in _grid(w, h, ps):
        patch = img.crop((x, y, mx, my))
        if mx == w:
            patch = ImageOps.pad(patch, (ps, patch.height), centering=(0, 0))
        if my == h:
            patch = ImageOps.pad(patch, (patch.width, ps), centering=(0, 0))
        patch.save(os.path.join(out, _name(x, y, mx, my)), "png")
        n += 1
    return n


def patchify_pillow_fastpng(src, out, ps):
    """Same as current, but PNG compress_level=1 (encoding is the hot spot)."""
    from PIL import Image, ImageOps

    img = Image.open(src)
    w, h = img.width, img.height
    n = 0
    for x, y, mx, my in _grid(w, h, ps):
        patch = img.crop((x, y, mx, my))
        if mx == w:
            patch = ImageOps.pad(patch, (ps, patch.height), centering=(0, 0))
        if my == h:
            patch = ImageOps.pad(patch, (patch.width, ps), centering=(0, 0))
        patch.save(os.path.join(out, _name(x, y, mx, my)), "png", compress_level=1)
        n += 1
    return n


def _pillow_worker(args):
    src, out, ps, xs = args
    from PIL import Image, ImageOps

    img = Image.open(src)
    img.load()
    w, h = img.width, img.height
    n = 0
    for x in xs:
        for y in range(0, h, ps):
            mx, my = min(x + ps, w), min(y + ps, h)
            patch = img.crop((x, y, mx, my))
            if mx == w or my == h:
                patch = ImageOps.pad(patch, (ps, ps), centering=(0, 0))
            patch.save(os.path.join(out, _name(x, y, mx, my)), "png")
            n += 1
    return n


def patchify_pillow_mp(src, out, ps):
    """Current approach, columns split across processes (each decodes once)."""
    from concurrent.futures import ProcessPoolExecutor

    from PIL import Image

    w = Image.open(src).width
    workers = int(os.environ.get("BENCH_WORKERS", "4"))
    cols = list(range(0, w, ps))
    chunks = [cols[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers) as ex:
        return sum(ex.map(_pillow_worker, [(src, out, ps, c) for c in chunks]))


def patchify_pyvips(src, out, ps):
    """pyvips: decode to memory once, crop + embed (pad) + pngsave per patch."""
    import pyvips

    img = pyvips.Image.new_from_file(src).copy_memory()
    w, h = img.width, img.height
    n = 0
    for x, y, mx, my in _grid(w, h, ps):
        patch = img.crop(x, y, mx - x, my - y)
        if patch.width != ps or patch.height != ps:
            patch = patch.embed(0, 0, ps, ps, extend="background", background=0)
        patch.pngsave(os.path.join(out, _name(x, y, mx, my)))
        n += 1
    return n


def patchify_pyvips_lazy(src, out, ps):
    """pyvips without copy_memory (relies on libvips' own random access)."""
    import pyvips

    img = pyvips.Image.new_from_file(src)
    w, h = img.width, img.height
    n = 0
    for x, y, mx, my in _grid(w, h, ps):
        patch = img.crop(x, y, mx - x, my - y)
        if patch.width != ps or patch.height != ps:
            patch = patch.embed(0, 0, ps, ps, extend="background", background=0)
        patch.pngsave(os.path.join(out, _name(x, y, mx, my)))
        n += 1
    return n


def patchify_pyvips_dzsave(src, out, ps):
    """pyvips dzsave: libvips writes all tiles itself (threaded). Different
    file layout ({row}/{col}.png), so filenames would need mapping."""
    import pyvips

    img = pyvips.Image.new_from_file(src, access="sequential")
    img.dzsave(
        os.path.join(out, "dz"),
        layout="google",
        tile_size=ps,
        overlap=0,
        depth="one",
        suffix=".png",
        background=0,
    )
    return sum(len(f) for _, _, f in os.walk(out))


def patchify_opencv(src, out, ps):
    """OpenCV: imread full image, numpy slicing, imwrite (compression 6 to
    match Pillow's default)."""
    import cv2
    import numpy as np

    a = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    h, w = a.shape[:2]
    params = [cv2.IMWRITE_PNG_COMPRESSION, 6]
    n = 0
    for x, y, mx, my in _grid(w, h, ps):
        patch = a[y:my, x:mx]
        if patch.shape[0] != ps or patch.shape[1] != ps:
            pad = np.zeros((ps, ps) + a.shape[2:], dtype=a.dtype)
            pad[: patch.shape[0], : patch.shape[1]] = patch
            patch = pad
        cv2.imwrite(os.path.join(out, _name(x, y, mx, my)), patch, params)
        n += 1
    return n


METHODS = {
    "load": [
        load_pillow_header,
        load_pyvips_header,
        load_pillow_full,
        load_pyvips_full,
        load_opencv_full,
        load_rasterio_full,
    ],
    "patchify": [
        patchify_pillow,
        patchify_pillow_fastpng,
        patchify_pillow_mp,
        patchify_pyvips,
        patchify_pyvips_lazy,
        patchify_pyvips_dzsave,
        patchify_opencv,
    ],
}
ALL = {f.__name__: f for fs in METHODS.values() for f in fs}


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------


def run_one(method, src, out, ps):
    """Run in this (fresh) process and print JSON."""
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    t0 = time.perf_counter()
    result = ALL[method](src, out, ps)
    dt = time.perf_counter() - t0
    # ru_maxrss survives execve on Linux (it would report the parent's peak),
    # so use VmHWM for this process; worker processes come from RUSAGE_CHILDREN.
    with open("/proc/self/status") as f:
        self_rss = next(int(ln.split()[1]) for ln in f if ln.startswith("VmHWM"))
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    size = sum(
        os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs
    )
    print(
        json.dumps(
            {
                "seconds": dt,
                "peak_rss_mb": max(self_rss, child_rss) / 1024,
                "result": result,
                "out_mb": size / 1e6,
            }
        )
    )


def make_variants(maps_dir: Path, work: Path) -> list[Path]:
    """Real PNG maps plus JPEG and tiled-TIFF copies (formats users also load)."""
    import pyvips

    work.mkdir(parents=True, exist_ok=True)
    out = []
    for png in sorted(maps_dir.glob("*.png")):
        out.append(png)
        img = pyvips.Image.new_from_file(str(png))
        rgb = img[:3] if img.bands == 4 else img
        jpg = work / f"{png.stem}.jpg"
        tif = work / f"{png.stem}_tiled.tif"
        if not jpg.exists():
            rgb.jpegsave(str(jpg), Q=90)
        if not tif.exists():
            rgb.tiffsave(
                str(tif),
                tile=True,
                tile_width=256,
                tile_height=256,
                compression="deflate",
            )
        out += [jpg, tif]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maps-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--patch-size", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--only", default="", help="comma-separated method names")
    p.add_argument("--formats", default="png,jpg,tif")
    p.add_argument("--patchify-formats", default="png,tif")
    p.add_argument("--json-out", type=Path)
    p.add_argument("--_child", nargs=3, help=argparse.SUPPRESS)
    a = p.parse_args()

    if a._child:
        run_one(a._child[0], a._child[1], a._child[2], a.patch_size)
        return

    only = set(filter(None, a.only.split(",")))
    images = make_variants(a.maps_dir, a.work_dir)
    rows = []
    for kind, fns in METHODS.items():
        fmts = a.formats if kind == "load" else a.patchify_formats
        for img in images:
            if img.suffix.lstrip(".") not in fmts.split(","):
                continue
            for fn in fns:
                if only and fn.__name__ not in only:
                    continue
                out = a.work_dir / "out" / fn.__name__
                times, mem, res, size = [], 0, None, 0
                err = None
                for _ in range(a.repeats):
                    cp = subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--maps-dir",
                            "x",
                            "--work-dir",
                            "x",
                            "--patch-size",
                            str(a.patch_size),
                            "--_child",
                            fn.__name__,
                            str(img),
                            str(out),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if cp.returncode:
                        err = cp.stderr.strip().splitlines()[-1]
                        break
                    r = json.loads(cp.stdout.strip().splitlines()[-1])
                    times.append(r["seconds"])
                    mem = max(mem, r["peak_rss_mb"])
                    res, size = r["result"], r["out_mb"]
                row = {
                    "kind": kind,
                    "method": fn.__name__,
                    "image": img.name,
                    "best_s": min(times) if times else None,
                    "median_s": sorted(times)[len(times) // 2] if times else None,
                    "peak_rss_mb": mem,
                    "result": res,
                    "out_mb": size,
                    "error": err,
                }
                rows.append(row)
                if err:
                    print(
                        f"{kind:8} {img.name:28} {fn.__name__:26} ERROR {err}",
                        flush=True,
                    )
                else:
                    print(
                        f"{kind:8} {img.name:28} {fn.__name__:26} "
                        f"best {row['best_s']:7.2f}s  rss {mem:7.0f} MB  out {size:6.1f} MB  {res}",
                        flush=True,
                    )
                shutil.rmtree(out, ignore_errors=True)
    if a.json_out:
        a.json_out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
