#!/usr/bin/env bash
# Caption-based retrieval, learned fusion and LLM re-ranking for Task 1, in order.
# Needs the CLAP audio embeddings (src.task1.embed_audio) already cached.
# The 7B models are loaded one after another, so a single GPU with ~18 GB free is enough.
#   bash scripts/audio_fusion.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# Lets PyTorch reuse fragmented GPU memory; the 7B models leave little headroom on 20 GB.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv run python -m src.task1.rewrite --model Qwen/Qwen2.5-7B-Instruct   # query captions
uv run python -m src.task1.caption_audio                              # clip captions

uv run python -m src.run configs/audio_caption_post.yaml
uv run python -m src.run configs/audio_fusion.yaml
for w in 0.3 0.5 0.7; do   # LLM scores are cached after the first run, so this is quick
  uv run python -m src.run configs/audio_fusion_rerank.yaml --set rerank.weight=$w \
    --set name=audio_fusion_rerank_w$w
done
