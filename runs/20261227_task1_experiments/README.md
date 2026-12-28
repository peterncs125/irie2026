# Result tables of the Task 1 experiments (26 to 27 December 2026, Colab A100)

Printed output of the scripts in `task1_final/` and `task1_final/experiments/`, copied unchanged from the run
folders. All scores are nDCG@10 on the 279 training queries, 5-fold out-of-fold. The numbers are summarised,
with conclusions, in [docs/experiment_log.md](../../docs/experiment_log.md).

| file | experiment |
|---|---|
| `rerank_top_k_cross_encoder_FINAL.txt` | final submission B: cross-encoder re-ranking, label statistics by rank, ceilings |
| `lora_peav_large_w30_e4_r8_lr0.0001_k1.0_rn32_hn16_1-40_stage2.txt` | final submission A: LoRA fine-tuning of PE-AV (the gentle setting) |
| `four_rankers_results.csv`, `efficiency_summary.md` | the four rewriters, one ranker each, and their average; timings |
| `sampled_rewrites_vs_models.txt` | several sampled rewrites of one model against several models |
| `ablation_of_the_14_scores.txt`, `failure_diagnosis.txt` | what each score of the base system contributes; where it loses points |
| other `lora_*.txt`, `score_mix_*.txt` | other fine-tuning settings and models, and their combinations (including the leak case) |
| `second_stage_*.txt`, `small_additions_*.csv` | second-stage ranker, a fourth audio-text model, BM25, feedback |
| `audio_judge_*.txt`, `rerank_top_k_audio_judge.txt` | an audio LLM as judge |
| `phrase_scores*.txt`, `synthetic_posts.txt`, `last_tries_*.txt` | phrase-level scores, synthetic posts, last attempts |
