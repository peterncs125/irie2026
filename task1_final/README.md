# Task 1: the two final submissions

The base system (`configs/audio_final.yaml`, [docs/task1.md](../docs/task1.md)) ranks the 2,239 clips
with a logistic-regression ranker over 14 scores, using one LLM rewrite of the post. The two files we
selected on Kaggle add three things on top of it:

```
post ──► 4 rewriters (Qwen2.5-7B, Qwen4-35B-A3B, Qwen3.8-27B, Muse Glimmer 1.5 30B)
           │  one short sound description per rewriter
           ▼
        14 scores per (query, clip) per rewriter            ← base system, cached index
        + 2 scores from PE-AV's text encoder after LoRA fine-tuning (rewrite, rewrite+post)
           │
           ▼
        4 logistic-regression rankers (one per rewriter), scores averaged      → submission A
           │
           ▼
        top 20 re-ordered with a text cross-encoder (bge-reranker-v2-m3)
        reading (post, the clip's two generated captions)                        → submission B
```

| | training nDCG@10 (5-fold, out-of-fold) | public | per query (A100) | peak GPU |
|---|---|---|---|---|
| base: 14 scores, 7B rewriter | 0.3485 | 0.345 | 1.2 s | 15 GB |
| four rankers averaged | 0.3684 | 0.365 | 12.1 s | 37 GB |
| A: + fine-tuned PE-AV text scores | 0.3761 | 0.387 | 12.2 s | 37 GB |
| B: + cross-encoder on the top 20 | 0.3787 | 0.390 | 12.3 s | 37 GB |

Paired bootstrap over the 279 training queries: base → four rankers +0.020 (95% CI 0.004 to 0.036,
p = .015); four rankers → A +0.008 (−0.003 to 0.018, p = .15); A → B +0.003 (−0.008 to 0.013, p = .63);
base → B +0.030 (0.013 to 0.047, p = .001). Only the first step and the total are significant on the
training queries; steps A and B were kept because the public scores moved the same way.

## Run

```bash
bash scripts/setup.sh                    # cached index (clip embeddings, captions, 7B rewrites); 2.7 h on an A100
bash task1_final/build_llama.sh                # llama.cpp server, tag b13019
uv run python -m task1_final.four_rewriters    # rewrites of the three larger models, four rankers, average
bash task1_final/run_final.sh                  # score tables, LoRA fine-tuning, re-ranking, comparison with the submitted files
```

| step | file | reads | writes | time on an A100 | GPU |
|---|---|---|---|---|---|
| three larger rewriters | `four_rewriters.py` | posts; GGUF files from Hugging Face | `runs/rewrite_study/…`, `runs/open_comparison/…/average.csv` | 0.28 s (7B, batched), 1.05 s, 1.25 s, 8.07 s per query; file download and load in addition | up to 37 GB |
| score tables | `build_scores.py` | cached index | `cache/scores/base_<rewriter>.npz` | a few minutes, CPU | none |
| fine-tuning | `lora_ft.py` | score tables, cached clip windows, training labels | `cache/scores/F_peav_large_w30_<rewriter>.npz`, LoRA matrices (4 MB), rankings | 6.5 min (training itself 1.6 min) | 17 GB |
| re-ranking | `ce_rerank.py` | the rankings above, captions | final ranking | 26 s for 19,160 pairs | 3 GB |
| comparison | `verify.py` | two submission files | counts of identical queries | seconds | none |

## Settings of the submitted runs

**Fine-tuning** (`lora_ft.py --tag peav_large_w30 --stage 2 --epochs 4 --rank 8 --lr 0.0001 --keep 1.0 --rand-neg 32`).
LoRA (rank 8, α 16) on the attention matrices of PE-AV's text encoder: 44 matrices, 1,081,344 trainable
parameters (0.34% of the encoder's 321 M). The audio encoder is frozen, so the cached clip vectors stay
valid. Loss per training query: each relevant clip against the clips judged 0 for that query and 32 random
clips nobody judged relevant (softmax, temperature 0.05, weighted by the grade), plus a term that keeps
the embeddings of 3,217 caption sentences (all distinct sentences of the Audio Flamingo captions) close
to the original encoder's. Batch 16, seed 0. Five
models are trained on four folds each and embed the held-out training queries; a sixth model trained on
all training queries embeds the test queries.

**Which fine-tuned scores are used.** The script also produces a third score (the query adapter refitted
on the fine-tuned vectors) and prints results for it. We do not use it. With stronger fine-tuning that
variant reached 0.411 on the training queries and 0.349 on the public leaderboard: label information
crosses the folds through the adapter. Only the two direct similarity scores are used.

**Re-ranking** (`ce_rerank.py`, defaults). `BAAI/bge-reranker-v2-m3` scores (post title and body, clip
caption) for each of the two captioners; the two scores are averaged. Inside the top 20:
new score = z(first stage) + w · z(cross-encoder). The weight w is chosen on four folds and applied to
the fifth (the folds chose 0.5, 0.5, 0.5, 0.3, 0.3); the test queries use w = 0.3. Texts are cut at 1,500
characters, 384 tokens per pair, batch 64, half precision.

## Keeping the system up to date

- New clips: 4.3 s per clip to embed and caption; no retraining needed.
- New labels: refit the adapters and rankers (about 4 min) and the fine-tuning (6.5 min), about 15 min in total.
- The cross-encoder is not trained on our labels and needs no update.

## Other experiments

`experiments/` holds the scripts of everything else we tried on Task 1 (phrase-level scores, FineLAP
frame scores, an audio LLM as judge, pseudo-labels, synthetic training posts, a second-stage ranker,
stronger fine-tuning, fine-tuning of the two CLAP models, clip priors, ranker bagging). None of it is part
of the submitted systems. Results and conclusions are in [docs/experiment_log.md](../docs/experiment_log.md).
They are kept as a record; run them from the repository root with `PYTHONPATH=.`, for example
`PYTHONPATH=. uv run python task1_final/experiments/mix.py runs/mix --mode ablate`.
