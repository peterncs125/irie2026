#!/usr/bin/env bash
# Task 1, follow-up to audio_finetune.sh:
#   1. where does fine-tuning peak? more epochs, 2 and 4 trained layers (beta 0.5)
#   2. fusion where the fine-tuned score replaces the overlapping CLAP scores
#      (clap_rewrite_tq and adapter) instead of being added next to them
#   bash scripts/audio_finetune_more.sh
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python -m src.run "$@"; }

for l in 2 4; do
  for e in 8 12; do
    run configs/audio_clap_finetune.yaml --set finetune.epochs=$e --set finetune.layers=$l \
      --set finetune.beta=0.5 --set name=finetune_e${e}_l${l}_b0.5
  done
done

feats="[clap_title_query,clap_finetuned,cap_post,cap_rewrite,ref,log_duration]"
for e in 5 8; do
  run configs/audio_fusion.yaml --set "features=$feats" --set finetune.epochs=$e \
    --set name=fusion_v2_finetune_e$e
done

latest() { ls -d runs/*_"$1"/ | tail -1; }
echo "== More fine-tuning vs CLAP rewrite v2 + post"
uv run python -m src.significance "$(latest clap_fusion_w10_rewrite_v2_post)" $(ls -d runs/*_finetune_e*_l*_b0.5/ | tail -5)
echo "== Fusion with fine-tuned score (replacing overlapping CLAP scores) vs fusion + adapter"
uv run python -m src.significance "$(latest fusion_v2_adapter_l10)" $(ls -d runs/*_fusion_v2_finetune_e*/ | tail -2)
