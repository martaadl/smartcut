#!/usr/bin/env bash
# Run locally on macOS/Linux; all data and computation stay on the cluster.
set -euo pipefail
eth_user="${1:-}"
minutes="${2:-15}"
local_port="${3:-8765}"
if [[ ! "$eth_user" =~ ^[a-z][a-z0-9_-]*$ || ! "$minutes" =~ ^[1-9][0-9]*$ || ! "$local_port" =~ ^[1-9][0-9]*$ ]] || ((minutes > 240 || local_port > 65535)); then
  printf 'Usage: open_from_laptop.sh ETH_USERNAME [minutes=15] [local_port=8765]\n' >&2
  exit 2
fi
for executable in ssh curl mktemp; do
  command -v "$executable" >/dev/null || { printf 'Required command missing: %s\n' "$executable" >&2; exit 1; }
done
umask 077
session_dir="$(mktemp -d /tmp/smartcut-laptop.XXXXXXXX)"
control="$session_dir/c"
cluster="${eth_user}@student-cluster.inf.ethz.ch"
remote_pid=""
tunnel_pid=""
job_id=""
compute_host=""
relay_port=""
access_token=""
master_ready=0

cleanup() {
  trap - EXIT
  if [[ "$master_ready" == 1 && "$job_id" =~ ^[0-9]+$ ]]; then
    ssh -n -S "$control" -o BatchMode=yes -o ConnectTimeout=5 "$cluster" \
      "scancel --user=$eth_user --account=dslab_cpu --name=smartcut-viewer $job_id" >/dev/null 2>&1 || true
  fi
  for child in "$tunnel_pid" "$remote_pid"; do
    if [[ -n "$child" ]]; then
      kill "$child" 2>/dev/null || true
      wait "$child" 2>/dev/null || true
    fi
  done
  if [[ "$master_ready" == 1 ]]; then
    ssh -S "$control" -O exit "$cluster" >/dev/null 2>&1 || true
  fi
  rm -rf -- "$session_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'Connecting to the student cluster as %s…\n' "$eth_user"
ssh -M -S "$control" -o ControlPersist=60 -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 -fN "$cluster"
master_ready=1
: >"$session_dir/server.log"
ssh -n -S "$control" "$cluster" \
  "bash /work/courses/dslab/team-05/smartcut/scripts/start_laptop_session.sh $minutes" \
  >"$session_dir/server.log" 2>&1 &
remote_pid=$!

scan_log() {
  local line detail
  while IFS= read -r line; do
    line="${line//$'\r'/}"
    case "$line" in
      'SMARTCUT_JOB '*) job_id="${line#SMARTCUT_JOB }" ;;
      'SMARTCUT_RELAY '*) relay_port="${line#SMARTCUT_RELAY }" ;;
      'Compute host: '*) detail="${line#Compute host: }"; compute_host="${detail%% |*}" ;;
      'SmartCut viewer: http://127.0.0.1:'*'/?token='*) access_token="${line#*\?token=}" ;;
    esac
  done <"$session_dir/server.log"
}

printf 'Preparing the environment and waiting for a CPU allocation…\n'
for ((attempt=0; attempt<900; attempt++)); do
  scan_log
  if [[ -n "$compute_host" && -n "$access_token" && -n "$relay_port" ]]; then break; fi
  if ! kill -0 "$remote_pid" 2>/dev/null; then
    cat "$session_dir/server.log" >&2
    exit 1
  fi
  sleep 1
done
if [[ ! "$job_id" =~ ^[0-9]+$ || ! "$compute_host" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ || ! "$access_token" =~ ^[A-Za-z0-9_-]{20,}$ || ! "$relay_port" =~ ^[1-9][0-9]{0,4}$ ]] || ((relay_port > 65535)); then
  printf 'The cluster did not return a valid viewer allocation and access link.\n' >&2
  exit 1
fi

# Forward through the existing authenticated login session.
# Slurm carries traffic to compute loopback without another SSH login.
ssh -n -N -S "$control" -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L "127.0.0.1:$local_port:127.0.0.1:$relay_port" "$cluster" \
  >"$session_dir/tunnel.log" 2>&1 &
tunnel_pid=$!
viewer_url="http://127.0.0.1:$local_port/?token=$access_token"
ready=0
for ((attempt=0; attempt<30; attempt++)); do
  if curl --silent --fail --max-time 2 --output /dev/null "$viewer_url"; then ready=1; break; fi
  if ! kill -0 "$tunnel_pid" 2>/dev/null || ! kill -0 "$remote_pid" 2>/dev/null; then break; fi
  sleep 1
done
if [[ "$ready" != 1 ]]; then
  printf 'Could not open the SSH tunnel. Check the cluster connection and whether local port %s is free.\n' "$local_port" >&2
  cat "$session_dir/tunnel.log" >&2
  exit 1
fi
printf '\nSmartCut is ready: %s\n' "$viewer_url"
printf 'Job %s · up to %s minutes · Ctrl+C stops the viewer and releases its job.\n' "$job_id" "$minutes"
if command -v open >/dev/null; then
  open "$viewer_url" >/dev/null 2>&1 || true
elif command -v xdg-open >/dev/null; then
  xdg-open "$viewer_url" >/dev/null 2>&1 || true
fi
wait "$remote_pid"
