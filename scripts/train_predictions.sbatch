#!/usr/bin/env bash
#SBATCH --job-name=moe-train-multi
#SBATCH --partition=pos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:hgx:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=1024G
#SBATCH --time=3-00:00:00
#SBATCH --output=runs/slurm/moe-train-multi-%j.out
#SBATCH --error=runs/slurm/moe-train-multi-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch}"
# shellcheck source=scripts/run_env.sh
source scripts/run_env.sh

export RUN_HOST_IP=$(detect_host_ip)
export RUN_GIT_TAG=$(detect_git_tag .)

job_id=$SLURM_JOB_ID
output="${OUTPUT:-runs/moe_train_${job_id}_${RUN_HOST_IP}_${RUN_GIT_TAG}}"
log_dir="$output/slurm/$job_id"
mkdir -p -- "$log_dir"
for stream in out err; do
    bootstrap="runs/slurm/moe-train-multi-${job_id}.$stream"
    if [[ -f "$bootstrap" ]]; then
        mv -- "$bootstrap" "$log_dir/slurm.$stream"
    fi
done
exec >>"$log_dir/slurm.out" 2>>"$log_dir/slurm.err"
cp -- "${BASH_SOURCE[0]}" "$log_dir/submit.sbatch"

predictions=("$@")
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:?Slurm did not assign visible GPUs}"
if (( ${#predictions[@]} == 0 || ${#predictions[@]} != ${#gpus[@]} )); then
    echo "Pass one P group for each GPU requested on this node." >&2
    exit 2
fi

write_group_run_meta "$output" "${predictions[@]}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"
pids=()
for index in "${!predictions[@]}"; do
    prediction=${predictions[index]}
    gpu=${gpus[index]}
    printf 'Starting %s on GPU %s (output=%s/%s)\n' "$prediction" "$gpu" "$output" "$prediction"
    CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python -u train.py \
        ${CONFIG:+--config "$CONFIG"} \
        ${RESUME:+--resume} \
        --prediction "$prediction" --output "$output/$prediction" \
        >"$log_dir/$prediction.out" 2>"$log_dir/$prediction.err" &
    pids+=("$!")
done

failed=0
for index in "${!pids[@]}"; do
    if wait "${pids[index]}"; then
        printf '%s completed\n' "${predictions[index]}"
    else
        printf '%s exited with status %s\n' "${predictions[index]}" "$?" >&2
        failed=1
    fi
done
exit "$failed"
