# syntax=docker/dockerfile:1.7
#
# MapReader container image.
#
# Build from the repository root (the build context must contain the source):
#
#   docker build -f container/Dockerfile -t mapreader .
#
# Build arguments:
#   PYTHON_VERSION     Python minor version for the base image (default 3.12)
#   TORCH_INDEX_URL    PyTorch wheel index; CPU by default. For NVIDIA GPUs use
#                      e.g. https://download.pytorch.org/whl/cu128 (the CUDA
#                      runtime ships inside the wheels, no CUDA base image needed)
#   MAX_JOBS           Parallel compile jobs for the text target (default 4)
#   MAPREADER_VERSION  PEP 440 version to stamp on the package, since .git is
#                      not sent to the build; see container/README.md.
#
# Targets:
#   runtime (default)  MapReader with classification/annotation dependencies
#   text               runtime + text-spotting extras (detectron2 & friends)

ARG PYTHON_VERSION=3.12

###############################################################################
# builder: resolve and install everything into a self-contained virtualenv
###############################################################################
FROM python:${PYTHON_VERSION}-slim-trixie AS builder
ARG PYTHON_VERSION
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

# UV_LINK_MODE=copy: the cache mount is a different filesystem from the venv.
# UV_COMPILE_BYTECODE=1: precompile .pyc at build time for faster startup.
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN uv venv --python "/usr/local/bin/python${PYTHON_VERSION}" "$VIRTUAL_ENV"

# Copy only what is needed to build the package. The directory name lets
# versioneer derive the version (parentdir_prefix = mapreader-) without .git.
ARG MAPREADER_VERSION=0+unknown
WORKDIR /src/mapreader-${MAPREADER_VERSION}
COPY setup.py setup.cfg versioneer.py README.md ./
COPY mapreader ./mapreader

# PyTorch is resolved in two passes so the CPU/GPU variant is exact and every
# other package still comes from PyPI at its best version:
#  1. Resolve MapReader against TORCH_INDEX_URL (first-index) to find the
#     newest torch/torchvision that index offers within setup.py's bounds, and
#     keep only those two pins (e.g. torch==2.12.0+cpu).
#  2. Install with those pins as constraints, resolving everything else across
#     both indexes. Without (1), first-index takes *every* package the PyTorch
#     index mirrors (certifi, requests, urllib3, ...) from there, years stale;
#     without the pins, best-match can swap in PyPI's default (CUDA) torch.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip compile setup.py --extra-index-url "$TORCH_INDEX_URL" \
        --no-header --no-annotate --quiet \
      | grep -E '^(torch|torchvision)==' > /opt/torch-constraints.txt \
 && cat /opt/torch-constraints.txt \
 && uv pip install --extra-index-url "$TORCH_INDEX_URL" \
        --index-strategy unsafe-best-match \
        --constraints /opt/torch-constraints.txt .

###############################################################################
# base: slim runtime OS layer shared by the final images (no Python deps yet)
###############################################################################
FROM python:${PYTHON_VERSION}-slim-trixie AS base

ARG MAPREADER_VERSION=0+unknown
LABEL org.opencontainers.image.title="MapReader" \
      org.opencontainers.image.description="A computer vision pipeline for exploring and analyzing images at scale" \
      org.opencontainers.image.source="https://github.com/maps-as-data/MapReader" \
      org.opencontainers.image.documentation="https://mapreader.readthedocs.io/" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${MAPREADER_VERSION}"

# libexpat1: required by the GDAL bundled in the rasterio/fiona wheels.
# libgl1/libglib2.0-0/libxcb1: required by opencv-python (setup.py pins the
#   GUI build rather than opencv-python-headless).
# tini: reaps zombies and forwards signals (Jupyter kernels, DataLoader workers).
# Versions are not pinned (DL3008): Debian removes superseded versions from the
# archive, so pins break builds; the base image tag fixes the release instead.
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libexpat1 \
        libgl1 \
        libglib2.0-0 \
        libxcb1 \
        tini \
 && rm -rf /var/lib/apt/lists/*

# The base image's system pip lags behind and is flagged by scanners; MapReader
# itself lives in /opt/venv, but keep the interpreter's own copy current too.
# hadolint ignore=DL3013
RUN python -m pip install --no-cache-dir --upgrade pip

# hadolint ignore=DL3064
ARG USERNAME=mapreader
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid "$USER_GID" "$USERNAME" \
 && useradd --uid "$USER_UID" --gid "$USER_GID" --create-home --shell /bin/bash "$USERNAME" \
 && mkdir /workspace \
 && chown "$USER_UID:$USER_GID" /workspace

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

USER ${USERNAME}
WORKDIR /workspace
EXPOSE 8888

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/bin/bash"]

###############################################################################
# text-builder / text: add the text-spotting stack, which compiles detectron2
# against the installed torch and so needs a toolchain (kept out of runtime)
###############################################################################
FROM builder AS text-builder
ARG TORCH_INDEX_URL

# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential git \
 && rm -rf /var/lib/apt/lists/*

COPY text-requirements.txt /tmp/text-requirements.txt
# --no-build-isolation: detectron2's setup.py imports torch at build time.
# Peak RAM is roughly (packages built at once) x MAX_JOBS x ~0.5-1.5 GB.
# UV_CONCURRENT_BUILDS=1 builds detectron2, DeepSolo, DPText-DETR, etc. one
# after another; MAX_JOBS caps compile jobs within each (torch's extension
# builder otherwise uses one per CPU). Lower MAX_JOBS if the build is OOM-killed.
ARG MAX_JOBS=4
RUN --mount=type=cache,target=/root/.cache/uv \
    MAX_JOBS="$MAX_JOBS" UV_CONCURRENT_BUILDS=1 uv pip install --no-build-isolation --extra-index-url "$TORCH_INDEX_URL" \
        --index-strategy unsafe-best-match \
        --constraints /opt/torch-constraints.txt \
        -r /tmp/text-requirements.txt

FROM base AS text
COPY --from=text-builder /opt/venv /opt/venv
RUN python -c "import mapreader, detectron2; print('mapreader', mapreader.__version__)"

###############################################################################
# runtime (default target, so it must stay the last stage)
###############################################################################
FROM base AS runtime
COPY --from=builder /opt/venv /opt/venv
# Fail the build if a shared library is missing from the runtime layer.
RUN python -c "import mapreader; print('mapreader', mapreader.__version__)"
