#!/usr/bin/env bash
# One-off setup on a GPU machine: the audio data, then every slow step whose output is cached
# under cache/. Each step skips work already done, so the script can be re-run after an
# interruption. Expects data/audio/ and data/video/ from Kaggle (see README).
#   bash scripts/setup.sh            # both tasks
#   bash scripts/setup.sh audio      # Task 1 only
#   bash scripts/setup.sh video      # Task 2 only
set -euo pipefail
cd "$(dirname "$0")/.."
PART="${1:-all}"
case "$PART" in all|audio|video) ;; *) echo "usage: bash scripts/setup.sh [all|audio|video]"; exit 2;; esac
# Lets PyTorch reuse fragmented GPU memory; the 7B models leave little headroom on 20 GB.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv sync
uv run python -c "from src.common.device import pick_device; print('device:', pick_device())"

if [ "$PART" != video ]; then
# Task 1 audio (3.1 GB, verified by checksum). download_corpus.py deletes its shards after
# extracting, so a re-run would fetch everything again; skip it once all clips are present.
if [ "$(ls data/audio/audio 2>/dev/null | wc -l)" -lt 2239 ]; then
  python3 data/audio/download_corpus.py
fi

# Task 1: the three audio-text models embed every clip window by window.
for tag in clap_fusion_w10 clap_msa_w10 peav_large_w30; do
  uv run python -m src.task1.experts.embed_audio --tag $tag
done
# Task 1: two audio captioners describe every clip.
uv run python -m src.task1.experts.caption_audio --model Qwen/Qwen2-Audio-7B-Instruct
uv run python -m src.task1.experts.caption_audio --model nvidia/audio-flamingo-3-hf --batch 1
# Task 1: an LLM rewrites every query into a short sound description.
uv run python -m src.task1.query.rewrite --model Qwen/Qwen2.5-7B-Instruct

fi

if [ "$PART" != audio ]; then
# Task 2: speech transcripts, frame embeddings, and a caption of every video.
uv run python -m src.task2.experts.transcribe
uv run python -m src.task2.experts.frames
uv run python -m src.task2.experts.caption_video
fi
