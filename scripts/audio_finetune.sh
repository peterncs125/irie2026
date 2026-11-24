#!/usr/bin/env bash
# Task 1: fine-tune CLAP's text side on the train labels (out-of-fold), small grid, then the
# best fusion with the fine-tuned score added, and significance tests. GPU, minutes per setting.
#   bash scripts/audio_finetune.sh
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python -m src.run "$@"; }

for e in 1 3 5; do
  for b in 0.5 1.0; do   # beta reuses the cached fine-tuned embeddings
    run configs/audio_clap_finetune.yaml --set finetune.epochs=$e --set finetune.beta=$b --set name=finetune_e${e}_b${b}
  done
done
run configs/audio_clap_finetune.yaml --set finetune.layers=4 --set finetune.beta=0.5 --set name=finetune_e3_l4_b0.5

feats="[clap_title_query,clap_rewrite_tq,cap_post,cap_rewrite,ref,log_duration,adapter,clap_finetuned]"
run configs/audio_fusion.yaml --set "features=$feats" --set adapter.lam=10 --set finetune.epochs=3 \
  --set name=fusion_v2_adapter_finetune

latest() { ls -d runs/*_"$1"/ | tail -1; }
echo "== Fine-tuned CLAP vs CLAP rewrite v2 + post"
uv run python -m src.significance "$(latest clap_fusion_w10_rewrite_v2_post)" $(ls -d runs/*_finetune_e*/ | tail -7)
echo "== Fusion + fine-tuned vs fusion + adapter"
uv run python -m src.significance "$(latest fusion_v2_adapter_l10)" "$(latest fusion_v2_adapter_finetune)"
