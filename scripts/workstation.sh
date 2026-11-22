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
python3 data/audio/download_corpus.py
uv run python -m src.task1.embed_audio

# Task 2: speech transcripts.
uv run python -m src.task2.transcribe --model "${WHISPER_MODEL:-large-v3}"

# Score every audio config; results are appended to runs/summary.csv.
for c in configs/audio_*.yaml; do uv run python -m src.run "$c"; done
