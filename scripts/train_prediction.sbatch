#!/usr/bin/env bash
#SBATCH --job-name=moe-train
#SBATCH --partition=pos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:hgx:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --output=runs/slurm/moe-train-%j.out
#SBATCH --error=runs/slurm/moe-train-%j.err
set -euo pipefail

if (( $# == 0 )); then
    echo "Usage: sbatch scripts/train_prediction.sbatch P1 [train.py options]" >&2
    exit 2
fi
prediction=$1
shift

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the project root}"
# shellcheck source=scripts/run_env.sh
source scripts/run_env.sh

export RUN_HOST_IP=$(detect_host_ip)
export RUN_GIT_TAG=$(detect_git_tag .)

job_id=$SLURM_JOB_ID
output="runs/${prediction}_${job_id}_${RUN_HOST_IP}_${RUN_GIT_TAG}"
train_args=()
while (( $# )); do
    case "$1" in
        --output) output=$2; shift 2 ;;
        --output=*) output=${1#*=}; shift ;;
        *) train_args+=("$1"); shift ;;
    esac
done

log_dir="$output/slurm/$job_id"
mkdir -p -- "$log_dir"
# Slurm opens these bootstrap files before this job can create its output directory.
for stream in out err; do
    bootstrap="runs/slurm/moe-train-${job_id}.$stream"
    if [[ -f "$bootstrap" ]]; then
        mv -- "$bootstrap" "$log_dir/slurm.$stream"
    fi
done
exec >>"$log_dir/slurm.out" 2>>"$log_dir/slurm.err"
cp -- "${BASH_SOURCE[0]}" "$log_dir/submit.sbatch"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"

exec .venv/bin/python -u train.py --prediction "$prediction" \
    --output "$output" "${train_args[@]}"
