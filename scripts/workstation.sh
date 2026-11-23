#!/usr/bin/env bash
# Run every expensive step on a GPU machine. Each step caches its output under cache/
# and skips work already done, so the script can be re-run after an interruption.
#
#   bash scripts/workstation.sh
#
# Expects video data already copied to data/video/ (queries/, video_ids.txt, videos/).
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync
uv run python -c "from src.device import pick_device; print('device:', pick_device())"

# Task 1: audio corpus (3.1 GB, verified by checksum) and CLAP window embeddings.
# download_corpus.py deletes its shards after extracting, so a re-run would fetch
# everything again; skip it once all 2,239 clips are present.
if [ "$(ls data/audio/audio 2>/dev/null | wc -l)" -lt 2239 ]; then
  python3 data/audio/download_corpus.py
fi
uv run python -m src.task1.embed_audio

# Task 2: speech transcripts.
uv run python -m src.task2.transcribe --model "${WHISPER_MODEL:-large-v3}"

# Task 1: rewrite queries into short audio captions with an LLM (~15 GB download, needs GPU).
uv run python -m src.task1.rewrite --model "${LLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

# Task 1: caption every clip with Qwen2-Audio-7B-Instruct (~16 GB download, needs ~18 GB GPU).
uv run python -m src.task1.caption_audio

# Score every audio config, then sweep the reference-audio settings.
# Results are appended to runs/summary.csv.
for c in configs/audio_*.yaml; do uv run python -m src.run "$c"; done
bash scripts/sweep_reference.sh
