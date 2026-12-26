# Notebook recordings

Scripted screen recordings of MapReader running in JupyterLab, for the docs.
They are made with [Galata](https://github.com/jupyterlab/jupyterlab/tree/main/galata)
(JupyterLab's Playwright test helpers): a Playwright "test" opens a notebook,
runs its cells one at a time with pauses, and Playwright saves a video of the
browser. `record.sh` trims the loading screen, re-encodes to VP9 WebM and copies
the clip to `docs/source/_static/recordings/`.

This is a prototype (see issue #421). The terminal recordings for the install
steps use asciinema instead.

## What's here

| File | Purpose |
| --- | --- |
| `env.sh` | Isolated environment: throwaway `HOME`, `TMPDIR`, XDG and Jupyter dirs, caches, all under `.work/` |
| `setup.sh` | One-off: Python 3.12 venv with MapReader (CPU-only torch) and JupyterLab 4.7, Node deps, Playwright's Chromium, and the map sheet the notebook loads |
| `fetch_maps.py` | Downloads one OS one-inch sheet (Glasgow) and its metadata into `.work/content/maps/` |
| `jupyter_server_config.py` | JupyterLab's Galata server config, serving `.work/content/` |
| `playwright.config.ts` | 1280×720 viewport, `video: 'on'`, starts JupyterLab |
| `notebooks/*.ipynb` | Notebooks to record (no outputs; they are run during recording) |
| `tests/*.spec.ts` | One spec per clip: what to run and how long to pause |
| `record.sh` | Runs the specs and writes the WebM files into the docs |

## Re-recording

Needs Node ≥ 20, `uv`, `ffmpeg` (with libvpx-vp9) and network access for the
first setup. `.work/` ends up around 5 GB: the venv (~2 GB, CPU-only torch), the uv download cache (~2 GB, safe to delete after setup), Chromium (~0.7 GB) and the 85 MB map sheet.

```bash
cd docs/notebook-recordings
./setup.sh      # once
./record.sh     # every time a clip should change
```

`record.sh` passes extra arguments on to `playwright test`, e.g.
`./record.sh --headed` to watch it run, or `./record.sh -g patchify` to record
one clip.

Nothing is written outside this folder: `env.sh` points `HOME`, `TMPDIR`, the
XDG base dirs, `JUPYTER_*_DIR`, `IPYTHONDIR`, `MPLCONFIGDIR` and the npm, uv and
Playwright caches into `.work/`. Set `RECORDING_WORK_DIR` to put it elsewhere,
but not in `/tmp` if that is a small tmpfs. Delete `.work/` to clean up.

## Adding a clip

1. Add a notebook without outputs to `notebooks/`. Paths are relative to
   `.work/content/`, which holds `maps/` from `fetch_maps.py`; extend that
   script if the notebook needs other data.
2. Copy `tests/load-and-patchify.spec.ts`, change `NOTEBOOK` and the pauses.
   The output file is named after `CLIP` in the spec.
   To skip through slow cells (a download, a long `patchify_all`), have the
   spec write `fast-forward.txt` to its `testInfo.outputPath()`: one
   `<from> <to>` line per stretch, in seconds since the video started (the same
   clock as `clip.txt`). `record.sh` plays those stretches at 8× (set
   `FAST_FORWARD` to change it). Clips without the file are only trimmed.
3. Run `./record.sh`, then embed the clip with a `.. raw:: html` `<video>` tag
   (see `docs/source/using-mapreader/step-by-step-guide/2-load.rst`).
