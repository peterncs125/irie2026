#!/usr/bin/env bash
# Paired significance tests for the main Task 1 findings, on the latest run of each name.
# Run it where the run folders are (runs/<time>_<name>/ are not in git).
#   bash scripts/audio_significance.sh
set -euo pipefail
cd "$(dirname "$0")/.."
latest() { ls -d runs/*_"$1"/ 2>/dev/null | tail -1; }
compare() {  # baseline name, then other names
  local base; base=$(latest "$1"); shift
  local others=(); for n in "$@"; do r=$(latest "$n"); [ -n "$r" ] && others+=("$r") || echo "missing run: $n"; done
  if [ -z "$base" ]; then echo "missing baseline run"; return; fi
  [ ${#others[@]} -gt 0 ] && uv run python -m src.significance "$base" "${others[@]}"
  echo
}

echo "== Query text for CLAP: original post vs LLM rewrites"
compare clap_fusion_w10_post clap_fusion_w10_rewrite_v2 clap_fusion_w10_rewrite_v2_post audio_clap_rewrite_tq_v1 audio_clap_post_windows

echo "== Rewrite prompt and length"
compare audio_clap_rewrite_tq_v1 audio_clap_rewrite_tq_v2 audio_clap_rewrite_tq_v3

echo "== Audio model: CLAP vs PE-AV (rewrite v2)"
compare clap_fusion_w10_rewrite_v2 peav_base_w30_rewrite_v2 peav_large_w30_rewrite_v2

echo "== Learned fusion vs best single CLAP run"
compare clap_fusion_w10_rewrite_v2_post fusion_v2

echo "== Additions to the fusion"
compare fusion_v2 fusion_v2_feedback fusion_v2_prior fusion_v2_feedback_prior

echo "== Pseudo-relevance feedback on CLAP"
compare clap_fusion_w10_rewrite_v2_post feedback_k5_b0.2 feedback_k3_b0.2 feedback_k10_b0.6
