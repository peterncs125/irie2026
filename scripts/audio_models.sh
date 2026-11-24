#!/usr/bin/env bash
# Task 1: does a different audio-text model match better than LAION-CLAP?
# Embeds the corpus with Meta PE-AV, then runs the same query texts with each model.
#   bash scripts/audio_models.sh              # PE-AV base
#   PEAV=large bash scripts/audio_models.sh   # PE-AV large
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag="peav_${PEAV:-base}_w30"
run() { uv run python -m src.run "$@"; }

uv run python -m src.task1.embed_audio --tag "$tag"

for t in clap_fusion_w10 "$tag"; do
  run configs/audio_clap_title_query.yaml --set audio_tag=$t --set name=${t}_post
  run configs/audio_clap_rewrite.yaml    --set audio_tag=$t --set rewrite_tag=Qwen2.5-7B-Instruct_v2 --set name=${t}_rewrite_v2
  run configs/audio_clap_rewrite_tq.yaml --set audio_tag=$t --set rewrite_tag=Qwen2.5-7B-Instruct_v2 --set name=${t}_rewrite_v2_post
done
# Per-group comparison (clear requests vs film/game references vs links) of the runs above.
uv run python -m src.task1.breakdown $(ls -dt runs/*/ | head -6 | tac)
