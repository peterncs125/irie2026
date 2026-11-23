#!/usr/bin/env bash
# Research comparison for Task 1: which way should we translate between user language
# and item language? All runs use bge-m3 text matching, so only the translation differs.
#   none          post vs clip captions                  (audio_caption_post)
#   user -> item  LLM rewrite of the post vs captions    (audio_cap_rewrite)
#   item -> user  post vs LLM pseudo-requests per clip   (audio_d2q_max / _mean)
#   both          the two translated scores combined     (audio_both_directions)
# Needs clip captions (src.task1.caption_audio) and query rewrites (src.task1.rewrite).
set -euo pipefail
cd "$(dirname "$0")/.."
# Lets PyTorch reuse fragmented GPU memory; the 7B models leave little headroom on 20 GB.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv run python -m src.task1.doc2query          # pseudo-requests, ~2,239 LLM calls

for c in audio_caption_post audio_cap_rewrite audio_d2q_max audio_d2q_mean audio_both_directions; do
  uv run python -m src.run configs/$c.yaml
done
