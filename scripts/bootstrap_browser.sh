#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$project_dir/scripts/bootstrap.sh"
"/scratch/users/${USER}/dslab/smartcut-venv/bin/python" -m pip install --only-binary=:all: \
  -r "$project_dir/requirements-browser.txt"
