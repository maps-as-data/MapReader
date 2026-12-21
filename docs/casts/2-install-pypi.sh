#!/usr/bin/env bash
# Step 2, Method 1: install MapReader from PyPI.
source "$(dirname "$0")/_lib.sh"

source mapreader/bin/activate
CAST_ENV=mapreader
say "Install MapReader from PyPI"
run "pip install mapreader"
say "Check that it installed"
run "pip list | grep mapreader"
finish
