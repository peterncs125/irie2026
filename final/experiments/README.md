# Experiments outside the final system (Task 1)

Kept as a record of what was tried. Nothing here is needed to reproduce the submissions.
Run from the repository root with `PYTHONPATH=.`; each file's first lines say what it does and how to call it.
Results: [docs/experiment_log.md](../../docs/experiment_log.md).

| file | question | outcome |
|---|---|---|
| `mix.py` | which stored scores should the ranker see (add, drop, ablate) | basis of every comparison; ablation of the 14 scores |
| `exp_fusion.py`, `diag_failures.py` | which feature sets help; where the ranker loses points | diagnosis only |
| `kp_make.py`, `ac_scores.py`, `b_scores.py`, `finelap_feats.py`, `exp6.py` | short sound-event phrases matched against windows, FineLAP frames and caption sentences | no gain (all six groups together −0.021 on the four-ranker average) |
| `oea_embed.py` | a fourth audio-text model (Omni-Embed-Audio) | no gain |
| `rw_samples.py`, `exp3.py` | do we need four different LLMs, or only several rewrites | different models help more than resampling one model |
| `synth_make.py`, `exp5.py` | adapters trained on synthetic posts written from captions | no gain |
| `xenc_scores.py`, `judge_check.py`, `top10_rerank.py` | an audio LLM judging (post, clip) pairs; pseudo-labels; re-ordering the top K | pseudo-labels failed; re-ordering the top 20: train +0.006, public 0.378 (below the cross-encoder) |
| `exp2.py`, `exp4.py` | second-stage ranker on the top 50; small single-number additions | train +0.018, public lower (over-fit); not used |
| `ft_mix.py` | fine-tuned scores of several audio-text models at once | PE-AV alone is best with gentle fine-tuning; strong fine-tuning with the adapter score leaks |
| `last_try.py` | dropping scores, clip priors, ranker bagging, three fine-tuning seeds | no reliable gain; 12-score variant public 0.381 |
| `case_study.py`, `ndcg_export.py`, `ndcg_excel.py` | per-query curves and listening pages for training queries | analysis only |
