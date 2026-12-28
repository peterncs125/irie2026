#!/usr/bin/env bash
# Task 1 (text -> audio), from the Kaggle data to the three submission files. No manual step.
# Needs data/audio/ from Kaggle (README, step 2) and a GPU (20 GB for the base system, about 40 GB
# for the largest of the three extra rewriters). Every step resumes where it stopped.
#   bash run_task1.sh
set -euo pipefail
cd "$(dirname "$0")"
bash scripts/setup.sh audio                        # clip embeddings, captions, 7B rewrites (cached)
bash scripts/audio_final.sh                        # base system            -> runs/<time>_audio_final/submission.csv
bash task1_final/build_llama.sh                    # llama.cpp server for the three larger rewriters
uv run python -m task1_final.four_rewriters        # four rankers averaged  -> submissions/task1_average_4_rankers.csv
bash task1_final/run_final.sh                      # fine-tuning, re-ranking -> submissions/task1_final_*.csv, compared with submissions/submitted/
