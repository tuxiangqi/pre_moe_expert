#!/usr/bin/env bash
#SBATCH --job-name=moe-opt
#SBATCH --partition=pos
#SBATCH --gres=gpu:hgx:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --output=runs/slurm/moe-opt-%A_%a.out
#SBATCH --error=runs/slurm/moe-opt-%A_%a.err
set -euo pipefail
cd /cognitive_comp/tuxiangqi/workspace/pre_expert
export OMP_NUM_THREADS=4
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mapfile -t configs < <(printf '%s\n' experiments/legacy/configs/e18_batch128/E[1-6]_P*.yaml | sort -V)
config=${configs[$SLURM_ARRAY_TASK_ID]}
name=$(basename "$config" .yaml)
out="/home/tuxiangqi/moe_prediction_runs/e18_batch128_${SLURM_ARRAY_JOB_ID}/tasks/${name}"
mkdir -p "$out"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/exit_code.txt"' EXIT
on_timeout() {
  trap - USR1
  echo "Time limit approaching; requeueing from the latest checkpoint" >&2
  if scontrol requeue "$SLURM_JOB_ID"; then
    exit 0
  else
    echo "Requeue failed" >&2
    exit 1
  fi
}
trap on_timeout USR1
printf 'task=%s config=%s node=%s\n' "$name" "$config" "$SLURMD_NODENAME"
nvidia-smi
if [[ ! -f "$out/preflight/preflight.json" ]]; then
  uv run --locked python scripts/preflight_e18.py --config "$config" --output "$out/preflight"
fi
resume=()
if [[ -f "$out/training/last.pt" ]]; then resume=(--resume "$out/training/last.pt"); fi
uv run --locked python train.py --config "$config" --output "$out/training" "${resume[@]}" >> "$out/console.log" 2>&1 &
child=$!
wait "$child"
