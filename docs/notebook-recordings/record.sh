#!/usr/bin/env bash
# Record the notebook clip(s) and copy them into the docs.
#   ./setup.sh    # once
#   ./record.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RECORDING_DIR"
out_dir="$(git rev-parse --show-toplevel)/docs/source/_static/recordings"
content="$RECORDING_WORK_DIR/content"

# Fresh copy of the notebook(s); drop outputs from earlier runs.
rm -rf "$content"/patches_* "$content"/.ipynb_checkpoints test-results
cp notebooks/*.ipynb "$content"/

playwright test "$@"

mkdir -p "$out_dir"
for dir in test-results/*/; do
  video="$dir/video.webm"
  [ -f "$video" ] || continue
  # The spec writes "<clip name> <seconds to trim>" once the notebook is ready.
  read -r name start < "$dir/clip.txt"
  # Trim the loading screen and re-encode: Playwright's own VP8 is fixed at a
  # low-ish bitrate; VP9 at crf 40 is both sharper for text and smaller.
  ffmpeg -y -loglevel error -ss "$start" -i "$video" \
    -c:v libvpx-vp9 -crf 40 -b:v 0 -row-mt 1 -an "$out_dir/$name.webm"
  echo "wrote $out_dir/$name.webm ($(du -h "$out_dir/$name.webm" | cut -f1))"
done
