#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
team_dir="$(dirname -- "$project_dir")"
venv_dir="/scratch/users/${USER}/dslab/smartcut-venv"
minutes="${1:-15}"
port="${2:-8765}"
if [[ ! "$minutes" =~ ^[1-9][0-9]*$ || ! "$port" =~ ^(0|[1-9][0-9]*)$ ]] || ((port > 65535)); then
  printf 'Usage: scripts/start_viewer.sh [minutes=15] [port=8765]\n' >&2
  exit 1
fi
if [[ ! -x "$venv_dir/bin/python" ]]; then
  printf 'Run scripts/bootstrap.sh first.\n' >&2
  exit 1
fi
if [[ ! -r "$team_dir/data/processed/manifest.json" && ! -r "$team_dir/data/raw/Dataset_2_search_queries.csv" ]]; then
  printf 'No query dataset or prepared catalog is available. Add the supplied data first.\n' >&2
  exit 1
fi
cd -- "$project_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  printf 'Starting one CPU for up to %s minutes. Allocated wall time uses course budget even while idle. Ctrl+C releases this session.\n' "$minutes"
  exec srun --pty -A dslab_cpu -t "$minutes" --cpus-per-task=1 --mem=4G \
    bash "$project_dir/scripts/start_viewer.sh" "$minutes" "$port"
fi
printf 'Compute host: %s | Slurm job: %s\n' "$(hostname -f)" "$SLURM_JOB_ID"
printf 'An existing allocation keeps its original time limit. In Jupyter, use Hub > Stop My Server to release it; closing the browser or stopping this viewer does not release the Hub allocation.\n'
printf 'Forward port %s from this compute session with VS Code Ports or an SSH tunnel.\n' "$port"
exec "$venv_dir/bin/python" -m smartcut.server --data "$team_dir/data/processed" --port "$port" --host 127.0.0.1
