# Task 1 method: text → audio retrieval

## The problem
Each query is a real forum post asking for a sound: a title plus a long, chatty body
(median ~55 words, up to 446). For each of 200 test queries we rank 2,239 Freesound clips
(median 15 s long, some over an hour). Scoring is nDCG@10 against graded judgments
(2 relevant, 1 partly relevant). We have 279 training queries with judgments.

The main difficulty: people describe sounds by context and impression ("the spine-tingling
sound from horror movies"), while audio models represent them acoustically. About a third
of queries refer to a film, game, show or song, and about 20% contain a link we cannot follow.

## Overview
The final method (`configs/audio_final.yaml`) has three mechanisms. Each produces scores for
every (query, clip) pair; a logistic regression combines the 14 scores into one ranking.

```
post ──► LLM rewrite ─┐
                      ├─► 3 audio-text models ──(+ adapter each)──┐
clips ── audio ───────┘                                           ├─► 14 scores ─► logistic regression ─► ranking
clips ──► 2 captioners ──► captions ──► bge-m3 text matching ─────┘
```

### 1. Read the request
An LLM (Qwen2.5-7B-Instruct) rewrites each post into 1–3 short sound descriptions, e.g.
"bed springs scraping against wood, with subtle modulation". The prompt asks it to describe
what is heard, to turn named films/games into how the sound actually sounds, and to state
what the sound should be like rather than what it should not be (embedding models largely
ignore "not"). Every expert reads both the rewrite alone and the rewrite together with the
original post: the rewrite removes chatter, the post keeps the user's own words.
Code: `src/task1/query/`.

### 2. Several experts
Five experts score every clip, each in its own way:
- **Three audio-text models** embed text and audio in a shared space: LAION-CLAP (general
  sounds), LAION-CLAP music/speech (larger audio encoder, different training data) and
  Meta PE-AV large (a different model family). Each clip is cut into windows (10 s for CLAP,
  30 s for PE-AV), and a clip scores as its best window, because the requested sound is often
  only one part of a long recording.
- **Two audio captioners** (Qwen2-Audio-7B-Instruct, Audio Flamingo 3) describe each clip in
  words (up to three 30 s segments for long clips). A text embedder (bge-m3) then matches the
  post and the rewrite against these descriptions.

No expert is good alone, but they make different mistakes, so combining them helps most of all.
Code: `src/task1/experts/`.

### 3. Learn from the labelled examples
For each audio model, an **adapter** learns a small linear correction of the query vector
from the training judgments: it moves a request towards the audio of the clips people
accepted for it, including loose "good substitutes" that no literal description would find.
It is a closed-form ridge regression pulled towards "change nothing", with one setting
(lambda = 10). Code: `src/task1/learning/adapter.py`.

### Combining the scores
Per query, each score is standardised across all clips. A logistic regression learns one
weight per score from the judged pairs (relevant vs. judged-not-relevant clips, plus random
unjudged clips as easy negatives). Code: `src/task1/learning/features.py`, `ltr.py`.

## The 14 scores
| score | for each of |
|---|---|
| audio model reads the rewrite | CLAP, CLAP music/speech, PE-AV |
| audio model reads the rewrite + post | CLAP, CLAP music/speech, PE-AV |
| audio model reads the adapted query | CLAP, CLAP music/speech, PE-AV |
| bge-m3: post vs. captions | Qwen2-Audio, Audio Flamingo 3 |
| bge-m3: rewrite vs. captions | Qwen2-Audio, Audio Flamingo 3 |
| clip length (log) | |

## Evaluation protocol
- **No test labels anywhere.** Everything is tuned on the 279 training queries.
- **Out-of-fold scoring.** Everything learned from labels (adapters, combiner) is trained
  with 5-fold cross-validation over queries: each training query is scored by a model that
  never saw its judgments. Test queries use models fitted on all training queries.
- **Paired significance tests.** Two runs are compared on the same queries with a paired
  randomisation test (10,000 sign flips) and a bootstrap 95% interval of the mean difference
  (`src/significance.py`). With 279 queries, differences below about 0.02 are usually noise.
- The cross-validated training score has tracked the Kaggle public score closely
  (0.256 → 0.255, 0.346 → 0.345).
