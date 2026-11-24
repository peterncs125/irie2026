#!/usr/bin/env bash
# Task 1: learned query adapter. Grid over lam (how far the map may move away from
# "change nothing") and beta (weight of the adapted score), then the best fusion with
# the adapter added, and significance tests against the baselines.
#   bash scripts/audio_adapter.sh
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python -m src.run "$@"; }

for lam in 1 3 10 30 100; do
  for b in 0.5 1.0; do
    run configs/audio_clap_adapter.yaml --set adapter.lam=$lam --set adapter.beta=$b --set name=adapter_l${lam}_b${b}
  done
done

base=(clap_title_query clap_rewrite_tq cap_post cap_rewrite ref log_duration)
join() { local IFS=,; echo "[$*]"; }
for lam in 3 10 30; do
  run configs/audio_fusion.yaml --set "features=$(join "${base[@]}" adapter)" --set adapter.lam=$lam --set name=fusion_v2_adapter_l$lam
done

latest() { ls -d runs/*_"$1"/ | tail -1; }
echo "== Adapter vs CLAP rewrite v2 + post"
uv run python -m src.significance "$(latest clap_fusion_w10_rewrite_v2_post)" $(for n in runs/*_adapter_l*_b*/; do echo "$n"; done | tail -10)
echo "== Fusion + adapter vs fusion"
uv run python -m src.significance "$(latest fusion_v2)" $(ls -d runs/*_fusion_v2_adapter_l*/ | tail -3)
