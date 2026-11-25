#!/usr/bin/env bash
# Task 1: two more "experts" for the fusion, compared with final_base: the compact fusion
# with adapters for every audio model, minus the scores that added nothing in the
# leave-one-out runs of audio_simplify.sh (reference audio, clip length, AF3 rewrite match).
#   A. Audio Flamingo 3 captions with the "use" prompt: how a sound designer would name and
#      use the sound, closer to how forum requests are phrased than acoustic captions.
#   B. Qwen3-Embedding-4B as a second text matcher next to bge-m3 for the caption scores.
#   bash scripts/audio_experts.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fusion() { uv run python -m src.run configs/audio_fusion.yaml --set adapter.lam=10 --set "features=[$1]" --set name=$2; }

uv run python -m src.task1.caption_audio --model nvidia/audio-flamingo-3-hf --prompt use --batch 1

af3=audio-flamingo-3-hf_v1
use=audio-flamingo-3-hf_use
compact="clap_title_query,clap_rewrite_tq,cap_post,cap_rewrite,adapter,clap_rewrite@peav_large_w30,clap_rewrite_tq@peav_large_w30,adapter@peav_large_w30,clap_rewrite@clap_msa_w10,clap_rewrite_tq@clap_msa_w10,adapter@clap_msa_w10,cap_post:$af3"
A="cap_post:$use,cap_rewrite:$use"
B="qcap_post,qcap_rewrite,qcap_post:$af3,qcap_rewrite:$af3"

fusion "$compact"        final_base
fusion "$compact,$A"     experts_use_captions
fusion "$compact,$B"     experts_qwen3_matcher
fusion "$compact,$A,$B,qcap_post:$use,qcap_rewrite:$use" experts_both

latest() { ls -d runs/*_"$1"/ | tail -1; }
echo "== Dropping reference audio, clip length and the AF3 rewrite match (vs simp_adapters, 0.349)"
uv run python -m src.significance "$(latest simp_adapters)" "$(latest final_base)"
echo "== New experts vs final_base"
uv run python -m src.significance "$(latest final_base)" \
  "$(latest experts_use_captions)" "$(latest experts_qwen3_matcher)" "$(latest experts_both)"
