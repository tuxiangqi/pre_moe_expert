#!/usr/bin/env bash
#SBATCH --job-name=moe-router
#SBATCH --partition=pos
#SBATCH --gres=gpu:hgx:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --array=0-17%4
#SBATCH --output=runs/slurm/router-%A_%a.out
#SBATCH --error=runs/slurm/router-%A_%a.err
set -euo pipefail
cd "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
[[ -f train_group.py ]] || { echo 'Submit from the new worktree root' >&2; exit 1; }
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mapfile -t configs < <(printf '%s\n' configs/router_study/groups/*.yaml | sort)
config=${configs[$SLURM_ARRAY_TASK_ID]}
name=$(basename "$config" .yaml)
out="${SUITE_OUTPUT:-runs/router_study_${SLURM_ARRAY_JOB_ID}}/${name}"
resume=()
if [[ -f "$out/last.pt" ]]; then resume=(--resume); fi
uv run --locked python train_group.py --config "$config" --output "$out" "${resume[@]}"
