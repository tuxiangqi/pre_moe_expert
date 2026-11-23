#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:?usage: run_e18.sh OUTPUT_DIR}
configs=(experiments/legacy/configs/e18/E1_P0.yaml experiments/legacy/configs/e18/E2_P0.yaml)
for e in 3 4 5 6; do
  for module in 1 2 3 4; do configs+=("experiments/legacy/configs/e18/E${e}_P${module}.yaml"); done
done
exec uv run --locked python run_experiments.py "${configs[@]}" --output "$output"
