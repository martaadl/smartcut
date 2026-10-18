#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv_dir="/scratch/users/${USER}/dslab/smartcut-venv"
mkdir -p "$(dirname -- "$venv_dir")"
if [[ ! -x "$venv_dir/bin/python" ]]; then
  python3 -m venv "$venv_dir"
fi
"$venv_dir/bin/python" -m pip install --only-binary=:all: -r "$project_dir/requirements.txt"
printf 'Environment ready: %s\n' "$venv_dir"
