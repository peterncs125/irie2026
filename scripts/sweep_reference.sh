#!/usr/bin/env bash
# Grid over the reference-audio weight (alpha) and number of neighbour queries (k).
# Every run is logged to runs/summary.csv; pick the best on train, then use it for test.
#   bash scripts/sweep_reference.sh [config]      (default configs/audio_clap_ref.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."
cfg="${1:-configs/audio_clap_ref.yaml}"
base="$(basename "$cfg" .yaml)"
for k in 3 5 10 20; do
  for a in 0.3 0.5 0.7 0.9; do
    uv run python -m src.run "$cfg" --set reference.k=$k --set reference.alpha=$a --set name="${base}_k${k}_a${a}"
  done
done
