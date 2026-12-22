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
  # Optionally, the spec lists "<from> <to>" stretches (slow cells) to play at
  # $FAST_FORWARD× speed. Build one ffmpeg filter that trims the loading screen
  # and splices normal and sped-up pieces back together.
  ff="$dir/fast-forward.txt"
  [ -f "$ff" ] || ff=/dev/null
  filter="$(awk -v s="$start" -v f="${FAST_FORWARD:-8}" '
    $1 > s && $2 > $1 {
      printf "[0:v]trim=start=%s:end=%s,setpts=PTS-STARTPTS[v%d];", s, $1, n++
      printf "[0:v]trim=start=%s:end=%s,setpts=(PTS-STARTPTS)/%s[v%d];", $1, $2, f, n++
      s = $2
    }
    END {
      printf "[0:v]trim=start=%s,setpts=PTS-STARTPTS[v%d];", s, n++
      for (i = 0; i < n; i++) printf "[v%d]", i
      printf "concat=n=%d:v=1:a=0[out]", n
    }' "$ff")"
  # Re-encode: Playwright's own VP8 is fixed at a low-ish bitrate; VP9 at
  # crf 40 is both sharper for text and smaller.
  ffmpeg -y -loglevel error -i "$video" -filter_complex "$filter" -map "[out]" \
    -c:v libvpx-vp9 -crf 40 -b:v 0 -row-mt 1 -an "$out_dir/$name.webm"
  echo "wrote $out_dir/$name.webm ($(du -h "$out_dir/$name.webm" | cut -f1))"
done
