#!/usr/bin/env bash
#SBATCH --job-name=moe-b-five
#SBATCH --partition=pos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:hgx:5
#SBATCH --cpus-per-task=60
#SBATCH --mem=1280G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=runs/slurm/b-five-%j.out
#SBATCH --error=runs/slurm/b-five-%j.err
set -euo pipefail
cd "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
out="${TRAIN_OUTPUT_ROOT:-runs/b_only_single_${SLURM_JOB_ID}}"
on_timeout() {
  trap - USR1
  echo 'Requeueing the five-GPU allocation; each incomplete group resumes its latest checkpoint' >&2
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap on_timeout USR1
.venv/bin/python -u -B scripts/run_b_only_single.py --output "$out" &
child=$!
wait "$child"
