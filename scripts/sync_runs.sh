#!/usr/bin/env bash
# Synchronize runs/ results in full between 192.168.77.1 (Slurm cluster) and 192.168.81.13 (8x4090).
#
# Safe by design:
# - Never uses --delete, so runs created on either machine are merged without deleting peer runs.
# - Uses -u (--update) and --partial, skipping transient *.tmp files and top-level runs/slurm/ bootstrap files.
# - Defaults to full bidirectional sync (pull then push), including checkpoints (*.pt), metrics, configs, and logs.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/.." && pwd)
cd "$repo_root"

# shellcheck source=scripts/run_env.sh
source scripts/run_env.sh

HOST_A_IP="192.168.77.1"
HOST_A_USER="tuxiangqi"
HOST_A_RUNS="/cognitive_comp/tuxiangqi/workspace/pre_expert/runs"

HOST_B_IP="192.168.81.13"
HOST_B_USER="tuxiangqi"
HOST_B_RUNS="/home/tuxiangqi/workspace/pre_moe_expert/runs"

mode="both"
ssh_port="${SSH_PORT:-22}"
remote_spec="${REMOTE_RUNS:-}"
local_runs="${LOCAL_RUNS:-$repo_root/runs}"
dry_run=0
exclude_pt=0

usage() {
    cat <<'EOF'
Usage:
  bash scripts/sync_runs.sh [both|push|pull] [options]

Modes:
  both                Pull from peer then push to peer (default)
  push                Push local runs/ -> peer runs/
  pull                Pull peer runs/ -> local runs/

Options:
  -n, --dry-run       Show what would be transferred without modifying files
  --no-pt             Skip *.pt checkpoints (fast sync of metrics/logs/configs only)
  --port PORT         SSH port (default: 22)
  --remote SPEC       Override peer target, e.g. tuxiangqi@192.168.81.13:/path/to/runs
  --local DIR         Override local runs directory (default: <repo>/runs)
  -h, --help          Show this help message
EOF
}

while (( $# )); do
    case "$1" in
        both|push|pull) mode=$1; shift ;;
        -n|--dry-run) dry_run=1; shift ;;
        --no-pt) exclude_pt=1; shift ;;
        --port) ssh_port=$2; shift 2 ;;
        --port=*) ssh_port=${1#*=}; shift ;;
        --remote) remote_spec=$2; shift 2 ;;
        --remote=*) remote_spec=${1#*=}; shift ;;
        --local) local_runs=$2; shift 2 ;;
        --local=*) local_runs=${1#*=}; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

current_ip=$(detect_host_ip)
if [[ -z "$remote_spec" ]]; then
    if [[ "$current_ip" == "$HOST_A_IP" ]]; then
        remote_spec="${HOST_B_USER}@${HOST_B_IP}:${HOST_B_RUNS}"
    elif [[ "$current_ip" == "$HOST_B_IP" ]]; then
        remote_spec="${HOST_A_USER}@${HOST_A_IP}:${HOST_A_RUNS}"
    else
        echo "Error: current host ($current_ip) is neither $HOST_A_IP nor $HOST_B_IP; pass --remote user@ip:/path/to/runs" >&2
        exit 2
    fi
fi

remote_host="${remote_spec%%:*}"
remote_dir="${remote_spec#*:}"
remote_dir="${remote_dir%/}"
local_runs="${local_runs%/}"

mkdir -p -- "$local_runs"
ssh_cmd="ssh -p ${ssh_port} -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10"
if (( dry_run == 0 )); then
    $ssh_cmd "$remote_host" "mkdir -p -- $(printf '%q' "$remote_dir")"
fi

rsync_opts=(
    -avzu
    --partial
    -e "$ssh_cmd"
    --exclude='*.tmp'
    --exclude='/slurm/'
    --exclude='__pycache__/'
)
(( dry_run == 1 )) && rsync_opts+=(-n --stats)
(( exclude_pt == 1 )) && rsync_opts+=(--exclude='*.pt')

run_rsync() {
    local src=$1
    local dst=$2
    local label=$3
    printf '=== [%s] %s -> %s ===\n' "$label" "$src" "$dst"
    set +e
    rsync "${rsync_opts[@]}" "$src" "$dst"
    local rc=$?
    set -e
    # Exit code 24 = "some files vanished before they could be transferred" (harmless during live checkpoint renames).
    if (( rc != 0 && rc != 24 )); then
        echo "Error: rsync ($label) failed with exit code $rc" >&2
        return "$rc"
    elif (( rc == 24 )); then
        echo "Notice: rsync ($label) reported vanished transient files during live training (exit 24, ignored)." >&2
    fi
}

if [[ "$mode" == "pull" || "$mode" == "both" ]]; then
    # Ensure remote directory exists even during --dry-run before pulling.
    if $ssh_cmd "$remote_host" "test -d $(printf '%q' "$remote_dir")"; then
        run_rsync "${remote_host}:${remote_dir}/" "${local_runs}/" "PULL"
    else
        printf '=== [PULL] Remote directory %s:%s does not exist yet; skipping pull ===\n' "$remote_host" "$remote_dir"
    fi
fi

if [[ "$mode" == "push" || "$mode" == "both" ]]; then
    run_rsync "${local_runs}/" "${remote_host}:${remote_dir}/" "PUSH"
fi

printf '=== Sync (%s) finished ===\n' "$mode"
