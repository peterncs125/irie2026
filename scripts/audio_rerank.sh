#!/usr/bin/env bash
# Task 1: an audio-language model listens to each top-20 clip and judges it against the post.
# The first run scores ~9,600 (query, clip) pairs on GPU (cached); the weight sweep after it
# reuses those scores. Ends with significance tests against the fusion without re-ranking.
#   bash scripts/audio_rerank.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { uv run python -m src.run "$@"; }

for w in 0.5 0.3 0.7 1.0; do
  run configs/audio_fusion_rerank.yaml --set rerank.weight=$w --set name=fusion_rerank_w$w
done

latest() { ls -d runs/*_"$1"/ | tail -1; }
uv run python -m src.significance "$(latest fusion_v2_adapter_l10)" $(ls -d runs/*_fusion_rerank_w*/ | tail -4)
