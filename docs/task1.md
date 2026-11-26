# Task 1: text → audio retrieval

**Result:** nDCG@10 0.346 on train (out-of-fold), **0.345 on Kaggle public**; course baselines
0.19 / 0.28 / 0.33. Config: `configs/audio_final.yaml`.

## Problem
- 200 test queries, each a forum post asking for a sound (title + chatty body, median ~55
  words). Rank 2,239 Freesound clips (median 15 s, some over an hour).
- 279 training queries with graded judgments (2 relevant, 1 partly relevant).
- Hard because people describe sounds by context ("the creepy sound from Silent Hill"),
  while audio models know acoustics. A third of the queries name a film, game or song.

## Method
Three mechanisms. Each produces scores for every (query, clip) pair, 14 in total, and a
logistic regression combines them.

```
post ──► LLM rewrite ─┐
                      ├─► 3 audio-text models ──(+ adapter each)──┐
clips ── audio ───────┘                                           ├─► 14 scores ─► logistic regression ─► ranking
clips ──► 2 captioners ──► captions ──► bge-m3 text matching ─────┘
```

1. **Read the request.** Qwen2.5-7B rewrites each post into 1–3 short sound descriptions
   ("bed springs scraping against wood"). Experts read the rewrite alone and the rewrite
   together with the post. Code: `src/task1/query/`.
2. **Several experts.**
   - Three audio-text models (LAION-CLAP, LAION-CLAP music/speech, Meta PE-AV) embed text
     and audio in one space. Clips are cut into 10 s or 30 s windows; a clip scores as its
     best window.
   - Two audio captioners (Qwen2-Audio, Audio Flamingo 3) describe each clip in words, and
     bge-m3 matches the post and the rewrite against these captions.

   Code: `src/task1/experts/`.
3. **Learn from the labels.** Per audio model, an *adapter* (a linear map, ridge regression
   pulled towards "no change", λ = 10) moves the query vector towards the audio of the clips
   judges accepted. The combiner's weights are learned from judged pairs too.
   Code: `src/task1/learning/`.

Before combining, each score is standardised per query (mean 0, standard deviation 1).

## Evaluation
- Everything learned from labels uses 5-fold cross-validation over queries, so each training
  query is scored by a model that never saw its judgments. Train scores tracked Kaggle
  closely (0.256 → 0.255, 0.346 → 0.345).
- Two runs are compared on the same queries with a paired randomisation test (p) and a
  bootstrap 95% interval of the difference (`src/significance.py`).

## How we got there
| step | train | Kaggle |
|---|---|---|
| CLAP, title only | 0.095 | |
| CLAP, title + body | 0.173 | |
| + LLM rewrite | 0.214 | |
| + learned combination with caption matching | 0.256 | 0.255 |
| + adapter for CLAP | 0.267 | |
| + PE-AV | 0.301 | 0.278 |
| + CLAP music/speech, Audio Flamingo 3 captions | 0.326 | 0.317 |
| + adapter for every audio model, then cleaned up (final) | 0.346 | 0.345 |

## What each part contributes
Each row removes one group of scores from the final method (`bash scripts/audio_final.sh ablations`).

| removed | train | change | 95% CI | p |
|---|---|---|---|---|
| LLM rewrite (experts read only the post) | 0.301 | −0.045 | [−0.063, −0.027] | 0.0001 |
| all experts except CLAP | 0.226 | −0.120 | [−0.146, −0.095] | 0.0001 |
| PE-AV | 0.311 | −0.035 | [−0.050, −0.021] | 0.0001 |
| caption matching | 0.325 | −0.021 | [−0.037, −0.006] | 0.007 |
| CLAP | 0.337 | −0.010 | [−0.021, +0.001] | 0.09 |
| CLAP music/speech | 0.340 | −0.006 | [−0.018, +0.007] | 0.35 |
| adapters | 0.322 | −0.024 | [−0.040, −0.008] | 0.003 |

- **Several experts** matter most: one model alone loses a third of the score.
- The two CLAP models can stand in for each other, so dropping either one is not
  significant. Dropping CLAP music/speech scored 0.323 on Kaggle (vs 0.345), so it was kept.
- The rewrite adds +0.045 and the adapters +0.024.

## What did not help
| idea | result |
|---|---|
| larger rewrite model (Qwen2.5-32B, 4-bit) | 0.331 vs 0.349 in the combination (p=0.08) |
| CLAP reading the whole post in 77-token pieces | worse: 0.150 vs 0.173 (p=0.002) |
| fine-tuning CLAP's text encoder on the labels | nothing on top of the adapters |
| reference audio from similar training queries | −0.001 (p=0.75) |
| more similar experts (PE-AV base, another CLAP checkpoint, a second text embedder) | +0.003 to +0.008, not significant |
| an audio LLM or a text LLM re-ranking the top 20 | +0.003 to +0.011 |
| pseudo-relevance feedback, popularity prior | +0.006 / +0.003, not significant |

## Where it still fails
- Queries naming a film, game or song score half as much as plain requests (0.120 vs 0.266
  with one model).
- Judges often accept creative substitutes no description finds (a white-noise machine for
  "ocean breeze").
- Many captions are generic ("sounds of things and mechanisms").

The code of every experiment is kept at git tags `v1-exploration` and `v2-exploration`.
