#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${JUPYTERHUB_SERVICE_PREFIX:-}" ]]; then
  printf 'Run this script from a terminal in the course JupyterHub CPU server.\n' >&2
  exit 1
fi
cd -- "$project_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "/scratch/users/${USER}/dslab/smartcut-venv/bin/python" -m smartcut.server \
  --data "$(dirname -- "$project_dir")/data/processed" --host 127.0.0.1 --port "${1:-8765}"
