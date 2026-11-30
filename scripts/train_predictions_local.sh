#!/usr/bin/env bash
# Launch multiple prediction groups in parallel on a standalone multi-GPU node (without Slurm).
#
# Examples (from project root on 192.168.81.13):
#   bash scripts/train_predictions_local.sh --gpus 0,1,2,3 --config configs/train_stride4.yaml P0_s4 S4_L4 S4_L8 S4_L16
#   bash scripts/train_predictions_local.sh --bg --gpus 0,1,2,3,4,5,6 --config configs/train_stride2.yaml P0_s2 S2_L4 S2_L8 S2_L16 S2_L24 S2_L32 S2_L38
#   bash scripts/train_predictions_local.sh --resume --output runs/moe_train_... --gpus 0,1,2,3 --config configs/train_stride4.yaml P0_s4 S4_L4 S4_L8 S4_L16
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/.." && pwd)
cd "$repo_root"

# shellcheck source=scripts/run_env.sh
source scripts/run_env.sh

gpu_list="${GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
config="${CONFIG:-}"
output="${OUTPUT:-}"
resume=0
background=0
orig_args=("$@")
predictions=()

usage() {
    cat <<'EOF'
Usage:
  bash scripts/train_predictions_local.sh [options] <P_GROUP_1> [P_GROUP_2 ...]

Options:
  --gpus 0,1,2,3      Comma-separated physical GPU IDs (one per prediction group)
  --config PATH       Training config YAML (e.g. configs/train_stride4.yaml)
  --output DIR        Explicit run output directory (default: runs/moe_train_<time>_<ip>_<gitsha>)
  --resume            Resume an interrupted run in --output
  --bg, --daemon      Detach with nohup and run in the background
  -h, --help          Show this help message
EOF
}

while (( $# )); do
    case "$1" in
        --gpus) gpu_list=$2; shift 2 ;;
        --gpus=*) gpu_list=${1#*=}; shift ;;
        --config) config=$2; shift 2 ;;
        --config=*) config=${1#*=}; shift ;;
        --output) output=$2; shift 2 ;;
        --output=*) output=${1#*=}; shift ;;
        --resume) resume=1; shift ;;
        --bg|--daemon) background=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; predictions+=("$@"); break ;;
        -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
        *) predictions+=("$1"); shift ;;
    esac
done

if (( ${#predictions[@]} == 0 )); then
    echo "Error: specify at least one prediction group." >&2
    usage >&2
    exit 2
fi

if [[ -z "$gpu_list" ]]; then
    total_gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
    if (( total_gpus > 0 && ${#predictions[@]} == total_gpus )); then
        gpu_list=$(seq -s, 0 $((total_gpus - 1)))
    else
        echo "Error: pass --gpus <id1,id2,...> matching the ${#predictions[@]} prediction groups." >&2
        exit 2
    fi
fi

IFS=, read -ra gpus <<< "$gpu_list"
if (( ${#predictions[@]} != ${#gpus[@]} )); then
    echo "Error: got ${#predictions[@]} prediction groups (${predictions[*]}) but ${#gpus[@]} GPUs ($gpu_list)." >&2
    exit 2
fi

if (( resume == 1 )) && [[ -z "$output" ]]; then
    echo "Error: --resume requires --output <existing_run_dir>." >&2
    exit 2
fi

export RUN_HOST_IP=$(detect_host_ip)
export RUN_GIT_TAG=$(detect_git_tag "$repo_root")
stamp=$(date +%Y%m%d_%H%M%S)
if [[ -z "$output" ]]; then
    output="runs/moe_train_${stamp}_${RUN_HOST_IP}_${RUN_GIT_TAG}"
fi

log_dir="$output/logs/$stamp"
mkdir -p -- "$log_dir"

if (( background == 1 )) && [[ -z "${_LOCAL_TRAIN_DAEMONIZED:-}" ]]; then
    export _LOCAL_TRAIN_DAEMONIZED=1
    nohup bash "${BASH_SOURCE[0]}" --output "$output" "${orig_args[@]}" \
        >"$log_dir/launcher.out" 2>"$log_dir/launcher.err" </dev/null &
    bg_pid=$!
    printf 'Started in background (PID %s)\n  Output: %s\n  Logs:   %s\n' "$bg_pid" "$output" "$log_dir"
    exit 0
fi

{
    printf '#!/usr/bin/env bash\n'
    printf 'cd %q\n' "$repo_root"
    printf 'exec bash %q' "${BASH_SOURCE[0]}"
    for arg in "${orig_args[@]}"; do
        printf ' %q' "$arg"
    done
    printf '\n'
} >"$log_dir/submit_local.sh"
chmod +x "$log_dir/submit_local.sh"

write_group_run_meta "$output" "${predictions[@]}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"

pids=()
trap 'for pid in "${pids[@]:-}"; do kill "$pid" 2>/dev/null || true; done' INT TERM

for index in "${!predictions[@]}"; do
    prediction=${predictions[index]}
    gpu=${gpus[index]}
    printf '[%s] Starting %s on GPU %s -> %s/%s\n' "$(date +%H:%M:%S)" "$prediction" "$gpu" "$output" "$prediction"
    cmd=(.venv/bin/python -u train.py --prediction "$prediction" --output "$output/$prediction")
    [[ -n "$config" ]] && cmd+=(--config "$config")
    (( resume == 1 )) && cmd+=(--resume)
    CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" \
        >"$log_dir/$prediction.out" 2>"$log_dir/$prediction.err" &
    pids+=("$!")
done

failed=0
for index in "${!pids[@]}"; do
    if wait "${pids[index]}"; then
        printf '[%s] %s completed\n' "$(date +%H:%M:%S)" "${predictions[index]}"
    else
        status=$?
        printf '[%s] %s exited with status %s (see %s/%s.err)\n' \
            "$(date +%H:%M:%S)" "${predictions[index]}" "$status" "$log_dir" "${predictions[index]}" >&2
        failed=1
    fi
done
exit "$failed"
