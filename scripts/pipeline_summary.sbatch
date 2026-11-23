#!/usr/bin/env bash
#SBATCH --job-name=moe-pipeline-summary
#SBATCH --partition=pos
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=runs/slurm/moe-pipeline-summary-%j.out
#SBATCH --error=runs/slurm/moe-pipeline-summary-%j.err
set -euo pipefail
cd /cognitive_comp/tuxiangqi/workspace/pre_expert
uv run --locked python scripts/summarize_pipeline.py
