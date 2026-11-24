#!/usr/bin/env bash
# Task 1: pre-train CLAP's text side on ~11,000 synthetic (LLM pseudo-request, clip) pairs from
# doc2query.py (no labels), then fine-tune on the real train labels as in audio_finetune.sh.
#   finetune.epochs=0 measures pre-training alone.
# Compared with the best plain fine-tuning (finetune_e5_b0.5, 0.244) and fusion + adapter (0.267).
#   bash scripts/audio_pretrain.sh
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python -m src.run "$@"; }
tag=Qwen2.5-7B-Instruct_v1__Qwen2-Audio-7B-Instruct_v1   # pseudo-requests from doc2query.py

uv run python -m src.task1.doc2query   # cached already where audio_directions.sh ran

for p in 1 2; do
  for e in 0 5; do
    run configs/audio_clap_finetune.yaml --set finetune.pretrain_epochs=$p --set finetune.pretrain_d2q_tag=$tag \
      --set finetune.epochs=$e --set finetune.beta=0.5 --set name=pretrain_p${p}_e${e}_b0.5
  done
done

feats="[clap_title_query,clap_rewrite_tq,cap_post,cap_rewrite,ref,log_duration,adapter,clap_finetuned]"
run configs/audio_fusion.yaml --set "features=$feats" --set adapter.lam=10 --set finetune.epochs=5 \
  --set finetune.pretrain_epochs=1 --set finetune.pretrain_d2q_tag=$tag --set name=fusion_v2_adapter_pretrain

latest() { ls -d runs/*_"$1"/ | tail -1; }
echo "== Pre-training (+ fine-tuning) vs best plain fine-tuning"
uv run python -m src.significance "$(latest finetune_e5_b0.5)" $(ls -d runs/*_pretrain_p*_e*_b0.5/ | tail -4)
echo "== Fusion + pre-trained fine-tuned score vs fusion + adapter"
uv run python -m src.significance "$(latest fusion_v2_adapter_l10)" "$(latest fusion_v2_adapter_pretrain)"
