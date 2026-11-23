#!/usr/bin/env bash
# One-off setup on a GPU machine: data, then every slow step whose output is cached
# under cache/. Each step skips work already done, so the script can be re-run.
# Experiments are separate: scripts/audio_fusion.sh, scripts/audio_directions.sh.
#
#   bash scripts/workstation.sh
#
# Expects data/audio/ and data/video/ from Kaggle (see README).
set -euo pipefail
cd "$(dirname "$0")/.."
# Lets PyTorch reuse fragmented GPU memory; the 7B models leave little headroom on 20 GB.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv sync
uv run python -c "from src.device import pick_device; print('device:', pick_device())"

# Task 1 audio (3.1 GB, verified by checksum). download_corpus.py deletes its shards after
# extracting, so a re-run would fetch everything again; skip it once all clips are present.
if [ "$(ls data/audio/audio 2>/dev/null | wc -l)" -lt 2239 ]; then
  python3 data/audio/download_corpus.py
fi

# Task 1 cached steps.
uv run python -m src.task1.embed_audio                          # CLAP window embeddings
uv run python -m src.task1.caption_audio                        # Qwen2-Audio clip captions
uv run python -m src.task1.rewrite --model Qwen/Qwen2.5-7B-Instruct   # LLM query rewrites
uv run python -m src.task1.doc2query                            # LLM pseudo-requests per clip

# Task 2 cached steps.
uv run python -m src.task2.transcribe --model "${WHISPER_MODEL:-large-v3}"
