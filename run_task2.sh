#!/usr/bin/env bash
# Task 2 (text -> video), from the Kaggle data to the submission file. No manual step.
# Needs data/video/ from Kaggle (README, step 2) and a 20 GB GPU. Every step resumes where it stopped.
#   bash run_task2.sh
set -euo pipefail
cd "$(dirname "$0")"
bash scripts/setup.sh video                        # transcripts, frame embeddings, video captions (cached)
bash scripts/video_final.sh                        # final method -> runs/<time>_video_final/submission.csv
NEW=$(ls -d runs/*_video_final | tail -1)/submission.csv
echo "--- Task 2: reproduced vs submitted (public 0.7666)"
uv run python -m task1_final.verify "$NEW" submissions/submitted/task2_final.csv || echo "DIFFERENT from the submitted file (see the counts above)"
