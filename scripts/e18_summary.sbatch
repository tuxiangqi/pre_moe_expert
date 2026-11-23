#!/usr/bin/env bash
#SBATCH --job-name=moe-summary
#SBATCH --partition=pos
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=runs/slurm/moe-summary-%j.out
#SBATCH --error=runs/slurm/moe-summary-%j.err
set -euo pipefail
cd /cognitive_comp/tuxiangqi/workspace/pre_expert
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
uv run --locked python scripts/summarize_e18.py "$EXPERIMENT_ROOT" --config-dir "${CONFIG_DIR:-experiments/legacy/configs/e18}"
