#!/usr/bin/env bash
# Step 1, Method 2: set up a virtual environment with venv.
source "$(dirname "$0")/_lib.sh"

say "Check which version of Python you have (3.9-3.12 is supported)"
run "python3 --version"
say "Create a virtual environment called mapreader"
run "python3 -m venv mapreader"
say "Activate it"
run "source mapreader/bin/activate"
CAST_ENV=mapreader
finish
