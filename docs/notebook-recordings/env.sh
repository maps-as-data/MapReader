# shellcheck shell=bash
# Source this file to get an isolated environment for recording.
#
# Everything (Python venv, Jupyter config/data/runtime, npm cache, Playwright
# browsers, matplotlib cache, temp files) goes under $RECORDING_WORK_DIR, so
# nothing is written to your real ~/.local/share/jupyter, ~/.jupyter, ~/.cache
# or /tmp. Defaults to ./.work next to this file (git-ignored). Don't point it at
# /tmp: torch and friends need a few GB and /tmp is often a small tmpfs.

_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RECORDING_DIR="$_here"
export RECORDING_WORK_DIR="${RECORDING_WORK_DIR:-$_here/.work}"
_w="$RECORDING_WORK_DIR"

# Throwaway home and XDG base dirs
export HOME="$_w/home"
export TMPDIR="$_w/tmp"
export XDG_CONFIG_HOME="$_w/xdg/config"
export XDG_DATA_HOME="$_w/xdg/data"
export XDG_CACHE_HOME="$_w/xdg/cache"
export XDG_STATE_HOME="$_w/xdg/state"
export XDG_RUNTIME_DIR="$_w/xdg/runtime"

# Jupyter / IPython / matplotlib, explicitly (belt and braces)
export JUPYTER_CONFIG_DIR="$_w/jupyter/config"
export JUPYTER_DATA_DIR="$_w/jupyter/data"
export JUPYTER_RUNTIME_DIR="$_w/jupyter/runtime"
export JUPYTER_PREFER_ENV_PATH=1
export JUPYTER_PLATFORM_DIRS=1
export IPYTHONDIR="$_w/ipython"
export MPLCONFIGDIR="$_w/matplotlib"

# Node / Playwright / uv caches
export npm_config_cache="$_w/npm-cache"
export PLAYWRIGHT_BROWSERS_PATH="$_w/ms-playwright"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$_w/uv-cache}"
export UV_PYTHON_INSTALL_DIR="$_w/uv-python"

export VIRTUAL_ENV="$_w/venv"
export PATH="$VIRTUAL_ENV/bin:$_here/node_modules/.bin:$PATH"

mkdir -p "$HOME" "$TMPDIR" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME" \
  "$XDG_STATE_HOME" "$XDG_RUNTIME_DIR" "$JUPYTER_CONFIG_DIR" "$JUPYTER_DATA_DIR" \
  "$JUPYTER_RUNTIME_DIR" "$IPYTHONDIR" "$MPLCONFIGDIR"
chmod 700 "$XDG_RUNTIME_DIR"

# MapReader uses joblib; by default it spawns one ~400 MB worker per core.
export LOKY_MAX_CPU_COUNT="${LOKY_MAX_CPU_COUNT:-2}"
unset _here _w
