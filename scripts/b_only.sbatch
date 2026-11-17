#!/usr/bin/env bash
#SBATCH --job-name=moe-b-only
#SBATCH --partition=pos
#SBATCH --gres=gpu:hgx:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-4%5
#SBATCH --output=runs/slurm/b-only-%A_%a.out
#SBATCH --error=runs/slurm/b-only-%A_%a.err
set -euo pipefail
# Submit from this worktree root. All outputs stay under that root.
cd "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
[[ -f train_group.py ]] || { echo 'Submit from the grouped-training project root' >&2; exit 1; }
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
groups=(P0 P1_B P2_B P3_B P4_B)
group=${groups[$SLURM_ARRAY_TASK_ID]}
out="runs/b_only_${SLURM_ARRAY_JOB_ID}/${group}"
mkdir -p "$out"
# An empty directory is accepted; existing runs require a valid group checkpoint.
resume=()
if [[ -f "$out/last.pt" ]]; then resume=(--resume); fi
on_timeout() {
  trap - USR1
  echo "Time limit approaching; requeueing from latest atomic checkpoint" >&2
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap on_timeout USR1
uv run --locked --no-sync python train_group.py --config "configs/b_only/groups/${group}.yaml" --output "$out" "${resume[@]}" &
child=$!
wait "$child"
