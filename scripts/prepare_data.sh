#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
team_dir="$(dirname -- "$project_dir")"
venv_dir="/scratch/users/${USER}/dslab/smartcut-venv"
catalog_path="${1:-$team_dir/data/raw/Dataset_1_catalog.csv}"
queries_path="${2:-$team_dir/data/raw/Dataset_2_search_queries.csv}"
output_path="${3:-$team_dir/data/processed}"
if [[ ! -x "$venv_dir/bin/python" ]]; then
  printf 'Run scripts/bootstrap.sh first.\n' >&2
  exit 1
fi
for source_path in "$catalog_path" "$queries_path"; do
  if [[ ! -r "$source_path" ]]; then
    printf 'Dataset is not readable: %s\n' "$source_path" >&2
    exit 1
  fi
done
cd -- "$project_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  exec srun -A dslab_cpu --time=00:30:00 --cpus-per-task=1 --mem=4G \
    "$venv_dir/bin/python" -m smartcut.prepare --catalog "$catalog_path" --queries "$queries_path" --output "$output_path"
fi
exec "$venv_dir/bin/python" -m smartcut.prepare --catalog "$catalog_path" --queries "$queries_path" --output "$output_path"
