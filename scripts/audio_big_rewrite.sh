#!/usr/bin/env bash
# Task 1: rewrite queries with a bigger LLM in 4-bit (same prompt v2 as the 7B rewrites).
# Bigger models know more films, games and famous sounds, which is where the rewrite is
# weakest (queries mentioning media score 0.12 vs 0.27). Tries Qwen2.5-32B (~18-19 GB in
# 4-bit, a tight fit) and falls back to Qwen2.5-14B; the load-time check stops a model
# that does not fit instead of letting it run slowly.
# Compared with the 7B rewrites in CLAP alone and in base15 (created by audio_experts.sh;
# it is rebuilt here if missing).
#   bash scripts/audio_big_rewrite.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { uv run python -m src.run "$@"; }

if uv run python -m src.task1.rewrite --model Qwen/Qwen2.5-32B-Instruct --load-4bit --prompt v2 --batch 2; then
  big=Qwen2.5-32B-Instruct_v2
else
  echo "!! 32B did not fit, falling back to 14B"
  uv run python -m src.task1.rewrite --model Qwen/Qwen2.5-14B-Instruct --load-4bit --prompt v2 --batch 4
  big=Qwen2.5-14B-Instruct_v2
fi

af3=audio-flamingo-3-hf_v1
compact="clap_title_query,clap_rewrite_tq,cap_post,cap_rewrite,ref,log_duration,adapter,clap_rewrite@peav_large_w30,clap_rewrite_tq@peav_large_w30,adapter@peav_large_w30,clap_rewrite@clap_msa_w10,clap_rewrite_tq@clap_msa_w10,adapter@clap_msa_w10,cap_post:$af3,cap_rewrite:$af3"

latest() { ls -d runs/*_"$1"/ 2>/dev/null | tail -1; }
[ -n "$(latest base15)" ] || run configs/audio_fusion.yaml --set adapter.lam=10 --set "features=[$compact]" --set name=base15
run configs/audio_clap_rewrite_tq.yaml --set rewrite_tag=$big --set name=bigrw_clap_rewrite_tq
run configs/audio_fusion.yaml --set adapter.lam=10 --set "features=[$compact]" --set rewrite_tag=$big --set name=bigrw_base15

latest() { ls -d runs/*_"$1"/ | tail -1; }
echo "== CLAP rewrite + post: bigger LLM vs 7B"
uv run python -m src.significance "$(latest clap_fusion_w10_rewrite_v2_post)" "$(latest bigrw_clap_rewrite_tq)"
echo "== Final base fusion: bigger LLM vs 7B"
uv run python -m src.significance "$(latest base15)" "$(latest bigrw_base15)"
echo "== By query type (media-mentioning queries are where a bigger LLM should help)"
uv run python -m src.task1.breakdown "$(latest clap_fusion_w10_rewrite_v2_post)" "$(latest bigrw_clap_rewrite_tq)" \
  "$(latest base15)" "$(latest bigrw_base15)"
