#!/usr/bin/env bash
# Re-record the installation casts used in the docs.
#
# Usage: docs/casts/record.sh [step ...]   (default: all steps)
#
# Needs asciinema (e.g. `uvx --from asciinema asciinema`) and a Python 3.9-3.12
# interpreter as `python3` on PATH. Recording happens in a throwaway HOME so
# your own prompt, paths and Jupyter kernels are not touched or shown.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../source/_static/casts"
asciinema="${ASCIINEMA:-asciinema}"
steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(1-venv 2-install-pypi 3-kernel)

# Set CAST_WORKDIR to record somewhere with more space than /tmp (installing
# torch needs several GB).
work="$(mktemp -d "${CAST_WORKDIR:-${TMPDIR:-/tmp}}/mapreader-casts.XXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/home" "$work/tmp"

for step in "${steps[@]}"; do
    echo "Recording $step..."
    (
        cd "$work/home"
        # Isolate from the real user: fresh HOME, XDG dirs and TMPDIR, no
        # Jupyter/IPython overrides, so nothing is written outside $work.
        env -u JUPYTER_DATA_DIR -u JUPYTER_CONFIG_DIR -u JUPYTER_PATH -u IPYTHONDIR \
            HOME="$work/home" TMPDIR="$work/tmp" \
            XDG_DATA_HOME="$work/home/.local/share" XDG_CONFIG_HOME="$work/home/.config" \
            XDG_CACHE_HOME="$work/home/.cache" XDG_STATE_HOME="$work/home/.local/state" \
            PIP_PROGRESS_BAR=off PIP_DISABLE_PIP_VERSION_CHECK=1 \
            $asciinema rec --overwrite --quiet \
            --cols 100 --rows 24 --idle-time-limit 1.5 \
            --title "MapReader install: $step" \
            -c "bash $here/$step.sh" "$out/$step.cast"
    )
done
