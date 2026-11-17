#!/usr/bin/env bash
#SBATCH --job-name=moe-rank
#SBATCH --partition=pos
#SBATCH --gres=gpu:hgx:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-8%6
#SBATCH --output=runs/slurm/rank-%A_%a.out
#SBATCH --error=runs/slurm/rank-%A_%a.err
set -euo pipefail
# Submit from this worktree root. All outputs stay under that root.
cd "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
[[ -f train_group.py ]] || { echo 'Submit from the grouped-training project root' >&2; exit 1; }
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
groups=(P0 P1_A P1_B P2_A P2_B P3_A P3_B P4_A P4_B)
group=${groups[$SLURM_ARRAY_TASK_ID]}
out="runs/bce_ranking_${SLURM_ARRAY_JOB_ID}/${group}"
mkdir -p "$out"
# An empty directory is accepted; existing runs require a valid group checkpoint.
resume=()
if [[ -f "$out/last.pt" ]]; then resume=(--resume); fi
uv run --locked python train_group.py --config "configs/bce_ranking/groups/${group}.yaml" --output "$out" "${resume[@]}"
