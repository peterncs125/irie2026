#!/usr/bin/env bash
# Task 1 baselines and the learned fusion of all scores. Needs the cached steps from
# scripts/workstation.sh. Results are appended to runs/summary.csv.
#   bash scripts/audio_fusion.sh
set -euo pipefail
cd "$(dirname "$0")/.."

for c in audio_random audio_clap_title audio_clap_title_query audio_clap_rewrite \
         audio_clap_rewrite_tq audio_fusion; do
  uv run python -m src.run configs/$c.yaml
done
