#!/usr/bin/env bash
# Task 1: make the fusion smaller and easier to explain, and try two more additions of the
# kind that already worked. Baseline: fusion_div_all (0.326, 15 scores).
#   1. compact: drop the two additions that did not help (PE-AV base, CLAP 630k)
#   2. compact + adapters for the other strong audio models
#   3. compact + one more LAION checkpoint (music_audioset)
#   4. compact with weaker / stronger regularisation (C)
#   5. compact with each score left out in turn: shows what every score contributes
#   bash scripts/audio_simplify.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { uv run python -m src.run "$@"; }
fusion() { run configs/audio_fusion.yaml --set adapter.lam=10 --set "features=[$1]" --set name=$2 "${@:3}"; }
join() { local IFS=,; echo "$*"; }

uv run python -m src.task1.embed_audio --tag clap_ma_w10

af3=audio-flamingo-3-hf_v1
compact=(clap_title_query clap_rewrite_tq cap_post cap_rewrite ref log_duration adapter
         clap_rewrite@peav_large_w30 clap_rewrite_tq@peav_large_w30
         clap_rewrite@clap_msa_w10 clap_rewrite_tq@clap_msa_w10
         cap_post:$af3 cap_rewrite:$af3)
C="$(join "${compact[@]}")"

fusion "$C"                                                  simp_compact
fusion "$C,adapter@peav_large_w30,adapter@clap_msa_w10"      simp_adapters
fusion "$C,clap_rewrite@clap_ma_w10,clap_rewrite_tq@clap_ma_w10" simp_ma
for c in 0.1 0.3 3; do fusion "$C" simp_compact_C$c --set ltr.C=$c; done

for drop in "${compact[@]}"; do
  keep=(); for f in "${compact[@]}"; do [ "$f" != "$drop" ] && keep+=("$f"); done
  fusion "$(join "${keep[@]}")" "simp_without_${drop//[:@]/_}"
done

latest() { ls -d runs/*_"$1"/ | tail -1; }
echo "== Variants vs all 15 scores (fusion_div_all)"
uv run python -m src.significance "$(latest fusion_div_all)" \
  $(for n in compact adapters ma compact_C0.1 compact_C0.3 compact_C3; do latest simp_$n; done)
echo "== Leave one score out of the compact fusion (negative diff = the score helps)"
uv run python -m src.significance "$(latest simp_compact)" $(ls -d runs/*_simp_without_*/ | tail -${#compact[@]})
