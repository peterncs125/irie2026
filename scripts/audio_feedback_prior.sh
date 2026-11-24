#!/usr/bin/env bash
# Task 1: pseudo-relevance feedback and a clip prior from train labels.
#   Part 1  CLAP (rewrite v2 + post) with feedback, small grid over k and beta.
#           Baseline without feedback: 0.214.
#   Part 2  Learned fusion (rewrite v2) with feedback and/or clip_prior added.
#           Baseline: 0.256.
# Needs the cached steps from scripts/workstation.sh. No GPU work.
#   bash scripts/audio_feedback_prior.sh
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python -m src.run "$@"; }

for k in 3 5 10; do
  for b in 0.2 0.4 0.6; do
    run configs/audio_clap_feedback.yaml --set feedback.k=$k --set feedback.beta=$b --set name=feedback_k${k}_b${b}
  done
done

base=(clap_title_query clap_rewrite_tq cap_post cap_rewrite ref log_duration)
join() { local IFS=,; echo "[$*]"; }
run configs/audio_fusion.yaml --set name=fusion_v2
run configs/audio_fusion.yaml --set "features=$(join "${base[@]}" feedback)" --set name=fusion_v2_feedback
run configs/audio_fusion.yaml --set "features=$(join "${base[@]}" clip_prior)" --set name=fusion_v2_prior
run configs/audio_fusion.yaml --set "features=$(join "${base[@]}" feedback clip_prior)" --set name=fusion_v2_feedback_prior
