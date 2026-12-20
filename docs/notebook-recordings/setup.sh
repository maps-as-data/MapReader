#!/usr/bin/env bash
# One-off setup: Python venv with MapReader (CPU torch) + JupyterLab, Node deps,
# Playwright's Chromium, and the map fixture the notebook loads.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RECORDING_DIR"
repo_root="$(git rev-parse --show-toplevel)"

if [ ! -x "$VIRTUAL_ENV/bin/python" ]; then
  uv venv --python 3.12 "$VIRTUAL_ENV"
fi
# CPU-only torch keeps the env small (no multi-GB CUDA wheels).
uv pip install --torch-backend cpu -e "$repo_root" "jupyterlab==4.7.*"

npm ci
npx playwright install chromium

python fetch_maps.py
