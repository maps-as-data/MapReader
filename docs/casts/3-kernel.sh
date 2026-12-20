#!/usr/bin/env bash
# Step 3: register the environment as a Jupyter kernel.
source "$(dirname "$0")/_lib.sh"

source mapreader/bin/activate
CAST_ENV=mapreader
say "Make the environment available in Jupyter notebooks"
run_tidy 'python -m ipykernel install --user --name mapreader --display-name "Python (mr_py)"'
finish
