#!/usr/bin/env bash
#SBATCH --job-name=moe-eval-topk
#SBATCH --partition=pos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:hgx:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/moe-eval-topk-%j.out
#SBATCH --error=runs/slurm/moe-eval-topk-%j.err
set -euo pipefail

if (( $# == 0 )); then
    echo "Usage: sbatch scripts/eval_topk_coverage.sbatch <run_dir_1> [run_dir_2 ...] [--ks 8,10,12,16 ...]" >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"

exec .venv/bin/python -u scripts/eval_topk_coverage.py "$@"
