# Benchmarks

Scripts for measuring MapReader's speed and memory use, and for comparing it with alternative approaches before we change how something works.

These scripts are not part of the `mapreader` package and are not run in CI. They may need extra libraries that MapReader itself doesn't depend on; each script's docstring lists what it needs.

## Scripts

| Script | What it measures | Related issue |
|---|---|---|
| [`load_patchify.py`](load_patchify.py) | Loading and patchifying large maps with the current Pillow approach vs pyvips (per-patch loop and `dzsave`), OpenCV, rasterio, lower PNG compression and multiprocessing | #632 |

## Running a benchmark

Use a separate virtual environment so the extra libraries don't end up in your MapReader environment, for example:

```bash
python -m venv .venv-bench
.venv-bench/bin/pip install pillow "pyvips[binary]" numpy opencv-python-headless rasterio
.venv-bench/bin/python benchmarks/load_patchify.py --maps-dir path/to/maps --work-dir path/to/work --json-out results.json
```

For realistic inputs, use the maps from [mapreader-examples](https://github.com/maps-as-data/mapreader-examples) (`notebooks/geospatial/maps/`). Keep inputs, outputs and results files outside the repository.

## Conventions for new benchmarks

- **One script per question**, named after what it measures (`load_patchify.py`, `classify_inference.py`, ...). Explain in the module docstring what is compared and how to run it.
- **Standalone:** don't add benchmark-only dependencies to MapReader's `setup.py`.
- **Real data where possible:** synthetic images compress and decode differently from scanned maps.
- **Fair comparisons:** check that the alternatives produce the same output (for example pixel-identical patches) before comparing their times, and match settings such as compression level.
- **Clean measurements:** run each case in a fresh process, repeat it (report the best or median), and record peak memory as well as time.
- **Report the context:** when posting results to an issue or PR, include the hardware, OS, Python and library versions, and the inputs used.

## Ideas for future benchmarks

Areas where measurements would help decide what to optimise:

- **Download** (`mapreader.download`): tile download and merge throughput for `SheetDownloader`, and image download for `IIIFDownloader`, including the effect of parallel requests.
- **Load, end to end** (`MapImages.patchify_all`): the full call including per-patch bookkeeping (`_images_constructor`, coordinates, polygons), with overlap and `square_cuts`, across patch sizes.
- **Load, other steps:** `calc_pixel_stats`, `add_metadata`, `save_patches_as_geotiffs` and `save_patches_to_geojson`.
- **Classify** (`mapreader.classify`): training and inference throughput by model, batch size, device (CPU or GPU) and number of `DataLoader` workers, and whether reading patches from disk is a bottleneck.
- **Spot text** (`mapreader.spot_text`): per-patch inference time for each text-spotting runner, and the cost of post-processing and of merging overlapping patch predictions.
- **Memory limits:** the largest map each step can handle within a given RAM budget, for example on a laptop or an HPC node.
- **Regression tracking:** a small fixed suite that runs before releases, to catch performance regressions over time.
