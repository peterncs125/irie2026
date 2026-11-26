#!/usr/bin/env bash
# Task 2: run the final method (configs/video_final.yaml) and its ablations.
# Needs the cached steps from scripts/setup.sh. The re-ranking step runs Qwen3-VL on the GPU
# (~70 min the first time; cached and resumable after that).
# The Kaggle file is runs/<time>_video_final/submission.csv.
#   bash scripts/video_final.sh               # final method only
#   bash scripts/video_final.sh ablations     # plus what each part contributes (more GPU time)
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m src.task2.ranking.rerank configs/video_final.yaml
uv run python -m src.run configs/video_final.yaml
if [ "${1:-}" = "ablations" ]; then
  uv run python -m src.task2.analysis.ablations --config configs/video_final.yaml
fi
