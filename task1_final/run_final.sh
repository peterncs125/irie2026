#!/usr/bin/env bash
# Task 1, the two final submissions, from the cached steps. No manual step.
# Needs:  scripts/setup.sh           (clip embeddings, captions, 7B rewrites)
#         task1_final/four_rewriters.py    (rewrites of the three larger models, four-ranker average)
# Writes: submissions/task1_final_finetuned.csv            (public 0.387)
#         submissions/task1_final_finetuned_reranked.csv   (public 0.390)
# GPU: about 17 GB for the fine-tuning (6.5 min on an A100), 3 GB for the re-ranking (1 min).
#   bash task1_final/run_final.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=runs/task1_final
mkdir -p "$OUT" submissions

# 1. the 14 scores of every rewriter as tables (CPU, a few minutes the first time)
uv run python -m task1_final.build_scores

# 2. LoRA fine-tuning of PE-AV's text encoder; five folds, then one model on all training queries
uv run python -m task1_final.lora_ft "$OUT/finetune" --tag peav_large_w30 --stage 2 --epochs 4 --rank 8 \
  --lr 0.0001 --keep 1.0 --rand-neg 32 --save-lora --time-online 10

# 3. cross-encoder re-ranking of the top 20 (weight chosen by nested cross-validation)
uv run python -m task1_final.ce_rerank "$OUT/rerank" --time-online 10 --stats

# With four rewriters cached the files end in __avg4; with fewer, the script still runs and says so.
FT=$(ls "$OUT"/finetune/submission_all14_plus_fine-tuned_rewrite_and_rewrite_post__avg*.csv | head -1)
RR=$(ls "$OUT"/rerank/submission_crossencoder_first20__avg*.csv | head -1)
case "$FT" in *__avg4.csv) ;; *) echo "WARNING: fewer than four rewriters were cached; this is not the submitted system ($FT)";; esac
cp "$FT" submissions/task1_final_finetuned.csv
cp "$RR" submissions/task1_final_finetuned_reranked.csv
echo "Training nDCG@10 (5-fold, out-of-fold): $OUT/finetune/tables.txt and $OUT/rerank/tables.txt"
echo "Expected with four rankers: 0.3761 with the fine-tuned scores, 0.3787 with re-ranking."

# 4. compare with the files we submitted to Kaggle (kept in submissions/submitted/)
for f in task1_final_finetuned task1_final_finetuned_reranked; do
  echo "--- $f: reproduced vs submitted"
  uv run python -m task1_final.verify "submissions/$f.csv" "submissions/submitted/$f.csv" || echo "DIFFERENT from the submitted file (see the counts above)"
done
