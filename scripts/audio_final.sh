#!/usr/bin/env bash
# Task 1: run the final method (configs/audio_final.yaml) and its group ablations.
# Needs the cached steps from scripts/setup.sh; no GPU work beyond embedding a few texts.
# The Kaggle file is runs/<time>_audio_final/submission.csv.
#   bash scripts/audio_final.sh               # final method only
#   bash scripts/audio_final.sh ablations     # plus what each mechanism contributes
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m src.run configs/audio_final.yaml
if [ "${1:-}" = "ablations" ]; then
  uv run python -m src.task1.analysis.ablations --config configs/audio_final.yaml
fi
