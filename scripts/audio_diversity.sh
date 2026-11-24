#!/usr/bin/env bash
# Task 1: more diverse signals in the fusion. Adding PE-AV scores gave +0.034 (0.267 -> 0.301,
# Kaggle 0.278), so this adds more audio models and the Audio Flamingo 3 captions, one group
# at a time and all together, each tested against fusion + adapter + PE-AV large.
#   bash scripts/audio_diversity.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { uv run python -m src.run "$@"; }

# Slow cached steps (GPU): two more LAION-CLAP checkpoints, Audio Flamingo 3 captions.
uv run python -m src.task1.embed_audio --tag clap_msa_w10
uv run python -m src.task1.embed_audio --tag clap_630k_w10
uv run python -m src.task1.caption_audio --model nvidia/audio-flamingo-3-hf

af3=audio-flamingo-3-hf_v1
base="clap_title_query,clap_rewrite_tq,cap_post,cap_rewrite,ref,log_duration,adapter,clap_rewrite@peav_large_w30,clap_rewrite_tq@peav_large_w30"
peav_base="clap_rewrite@peav_base_w30,clap_rewrite_tq@peav_base_w30"
msa="clap_rewrite@clap_msa_w10,clap_rewrite_tq@clap_msa_w10"
c630k="clap_rewrite@clap_630k_w10,clap_rewrite_tq@clap_630k_w10"
af3caps="cap_post:$af3,cap_rewrite:$af3"

fusion() { run configs/audio_fusion.yaml --set adapter.lam=10 --set "features=[$1]" --set name=$2; }
fusion "$base"                                   fusion_div_base
fusion "$base,$peav_base"                        fusion_div_peav_base
fusion "$base,$msa"                              fusion_div_msa
fusion "$base,$c630k"                            fusion_div_630k
fusion "$base,$af3caps"                          fusion_div_af3
fusion "$base,$peav_base,$msa,$c630k,$af3caps"   fusion_div_all

latest() { ls -d runs/*_"$1"/ | tail -1; }
uv run python -m src.significance "$(latest fusion_div_base)" \
  $(for n in peav_base msa 630k af3 all; do latest fusion_div_$n; done)
