#!/usr/bin/env bash
# Called over SSH by open_from_laptop.sh; owns only its new bounded batch job.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
minutes="${1:-15}"
if [[ ! "$minutes" =~ ^[1-9][0-9]*$ ]] || ((minutes > 240)); then
  printf 'Session length must be between 1 and 240 minutes.\n' >&2
  exit 2
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  printf 'Launch this helper from the cluster login node.\n' >&2
  exit 1
fi
umask 077
session_dir="$(mktemp -d "$HOME/.smartcut-session.XXXXXXXX")"
job_id=""
relay_pid=""
cleanup() {
  trap - EXIT
  if [[ -n "$relay_pid" ]]; then
    kill "$relay_pid" 2>/dev/null || true
    wait "$relay_pid" 2>/dev/null || true
  fi
  if [[ "$job_id" =~ ^[0-9]+$ ]]; then
    scancel --user="$USER" --account=dslab_cpu --name=smartcut-viewer "$job_id" >/dev/null 2>&1 || true
  fi
  rm -rf -- "$session_dir"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 141' PIPE
trap 'exit 143' TERM

bash "$project_dir/scripts/bootstrap.sh"
[[ -r "$project_dir/../data/processed/manifest.json" ]] || { printf 'The shared catalog index is missing.\n' >&2; exit 1; }
job_id="$(sbatch --parsable -A dslab_cpu --time="$minutes" --ntasks=1 --cpus-per-task=1 \
  --mem=4G --job-name=smartcut-viewer --output="$session_dir/viewer.log" \
  --error="$session_dir/viewer.log" --chdir="$project_dir" \
  --wrap="exec bash '$project_dir/scripts/start_viewer.sh' '$minutes' 0")"
job_id="${job_id%%;*}"
[[ "$job_id" =~ ^[0-9]+$ ]] || { printf 'Invalid batch job identifier.\n' >&2; exit 1; }
printf 'SMARTCUT_JOB %s\n' "$job_id"
next_line=1
stream_log() {
  local lines
  if [[ -f "$session_dir/viewer.log" ]]; then
    lines="$(wc -l <"$session_dir/viewer.log")"
    if ((lines >= next_line)); then
      sed -n "${next_line},${lines}p" "$session_dir/viewer.log"
      next_line=$((lines + 1))
    fi
  fi
}
while [[ -n "$(squeue -h -j "$job_id" -o '%i' 2>/dev/null)" ]]; do
  if [[ -z "$relay_pid" ]]; then
    viewer_port=""
    if [[ -r "$session_dir/viewer.log" ]]; then
      viewer_port="$(sed -nE 's,^SmartCut viewer: http://127\.0\.0\.1:([0-9]+)/\?token=.*,\1,p' "$session_dir/viewer.log")"
    fi
    if [[ "$viewer_port" =~ ^[1-9][0-9]{0,4}$ ]] && ((viewer_port <= 65535)); then
      python3 "$project_dir/scripts/relay_viewer.py" --job "$job_id" --port "$viewer_port" &
      relay_pid=$!
    fi
  elif ! kill -0 "$relay_pid" 2>/dev/null; then
    printf 'The loopback relay exited unexpectedly.\n' >&2
    exit 1
  fi
  stream_log
  sleep 1
done
stream_log
printf 'SmartCut allocation %s has ended.\n' "$job_id"
