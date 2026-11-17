#!/usr/bin/env bash
#SBATCH --job-name=moe-e18
#SBATCH --partition=pos
#SBATCH --gres=gpu:hgx:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=runs/slurm/%x-%j.out
#SBATCH --error=runs/slurm/%x-%j.err
set -euo pipefail
cd /cognitive_comp/tuxiangqi/workspace/pre_expert
export OMP_NUM_THREADS=8
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
output="runs/e18_${SLURM_JOB_ID}"
mkdir -p "$output"
nvidia-smi
uv run --locked python scripts/preflight_e18.py --output "$output"
scripts/run_e18.sh "$output/experiments"
