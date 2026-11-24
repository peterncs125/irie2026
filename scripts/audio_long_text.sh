#!/usr/bin/env bash
# Does CLAP's 77-token text limit hold Task 1 back?
#   (b) a longer rewrite (prompt v3, up to 45 words) that keeps every acoustic detail
#   (c) the whole post as consecutive 75-token pieces instead of only the first 77 tokens
# Compare with audio_clap_title_query (0.173) and rewrite v2 runs (0.188 / 0.214).
#   bash scripts/audio_long_text.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { uv run python -m src.run "$@"; }

uv run python -m src.task1.rewrite --prompt v3

run configs/audio_clap_post_windows.yaml                                                    # (c)
run configs/audio_clap_rewrite.yaml    --set rewrite_tag=Qwen2.5-7B-Instruct_v3 --set name=audio_clap_rewrite_v3     # (b)
run configs/audio_clap_rewrite_tq.yaml --set rewrite_tag=Qwen2.5-7B-Instruct_v3 --set name=audio_clap_rewrite_tq_v3  # (b) + post
