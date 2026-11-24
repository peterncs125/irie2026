#!/usr/bin/env bash
# Task 1, step A: are stronger audio captioners better? Captions only the gate set (relevant
# clips of 100 train queries, ~400 clips) with each candidate, then compares caption matching
# against the current Qwen2-Audio captions. Caption the full corpus only with a clear winner.
# Step C (no GPU): fusion with a second audio model's score added.
#   bash scripts/audio_better_captions.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# A. Gate captions. A failing model is reported and skipped, so the others still run.
uv run python -m src.task1.caption_audio --model Qwen/Qwen3-Omni-30B-A3B-Captioner --load-4bit --subset gate --batch 1 \
  || echo "!! Qwen3-Omni captioner failed"
uv run python -m src.task1.caption_audio --model nvidia/audio-flamingo-3-hf --subset gate --batch 1 \
  || echo "!! Audio Flamingo 3 failed"
# Captioners with missing gate captions (failed or unfinished) are skipped with a message.
uv run python -m src.task1.caption_gate Qwen2-Audio-7B-Instruct_v1 Qwen3-Omni-30B-A3B-Captioner_v1 audio-flamingo-3-hf_v1

# C. Fusion + adapter with PE-AV large scores added (embeddings cached by audio_models.sh).
uv run python -m src.run configs/audio_fusion.yaml --set adapter.lam=10 \
  --set "features=[clap_title_query,clap_rewrite_tq,cap_post,cap_rewrite,ref,log_duration,adapter,clap_rewrite@peav_large_w30,clap_rewrite_tq@peav_large_w30]" \
  --set name=fusion_v2_adapter_peav
latest() { ls -d runs/*_"$1"/ | tail -1; }
uv run python -m src.significance "$(latest fusion_v2_adapter_l10)" "$(latest fusion_v2_adapter_peav)"
