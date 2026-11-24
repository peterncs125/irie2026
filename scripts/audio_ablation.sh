#!/usr/bin/env bash
# Task 1 ablation: where does the score come from?
#   Part 1  CLAP only, with each query text: original post vs LLM rewrite (prompt v1, v2).
#   Part 2  Learned fusion with all scores, then with each score left out in turn.
# Needs the cached steps from scripts/workstation.sh. Results go to runs/summary.csv.
#   bash scripts/audio_ablation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { uv run python -m src.run "$@"; }

uv run python -m src.task1.rewrite --prompt v1    # cached already on most machines
uv run python -m src.task1.rewrite --prompt v2

# Part 1: CLAP only.
run configs/audio_clap_title_query.yaml
for v in v1 v2; do
  run configs/audio_clap_rewrite.yaml    --set rewrite_tag=Qwen2.5-7B-Instruct_$v --set name=audio_clap_rewrite_$v
  run configs/audio_clap_rewrite_tq.yaml --set rewrite_tag=Qwen2.5-7B-Instruct_$v --set name=audio_clap_rewrite_tq_$v
done

# Part 2: fusion, all scores and leave-one-out (rewrite prompt v1, as in the 0.245 run).
all=(clap_title_query clap_rewrite_tq cap_post cap_rewrite ref log_duration)
join() { local IFS=,; echo "[$*]"; }
run configs/audio_fusion.yaml --set name=fusion_all
for drop in "${all[@]}"; do
  keep=(); for f in "${all[@]}"; do [ "$f" != "$drop" ] && keep+=("$f"); done
  run configs/audio_fusion.yaml --set "features=$(join "${keep[@]}")" --set name=fusion_without_$drop
done
run configs/audio_fusion.yaml --set "features=[clap_title_query,clap_rewrite_tq]" --set name=fusion_clap_only
run configs/audio_fusion.yaml --set rewrite_tag=Qwen2.5-7B-Instruct_v2 --set name=fusion_all_rewrite_v2
