# Task 2: text → short video retrieval

**Result:** MRR@10 0.766 on train, 0.847 on dev, **0.767 on Kaggle public**; course baselines
0.40 / 0.52 / 0.56. Config: `configs/video_final.yaml`.

## Problem
- 176 test queries, each one sentence (median ~20 words) describing exactly one of 3,193
  vertical videos (median 35 s, at most 3 min, no titles or metadata).
- 106 labelled training queries (to tune), 60 labelled dev queries (to report).
- Most queries describe what is seen; about a quarter what is said, sometimes in Chinese,
  Japanese or Hindi. A third of the videos have no speech.
- Many near-duplicates by topic (several hydraulic-press or latte-art videos), so details
  decide.

## Method
Two stages: three experts build a shortlist, then a vision-language model orders it.

```
       ┌─► 16 frames ──► SigLIP 2 (best frame) ───────┐
video ─┼─► Whisper transcript ──► bge-m3 ─────────────┼─► fused score ─► top 20 ─► Qwen3-VL: "is this the video?" ─► ranking
       └─► 16 frames ──► Qwen3-VL caption ──► bge-m3 ─┘
```

**Stage 1: shortlist.**
- **Frames:** 16 evenly spaced frames. SigLIP 2 embeds images and text in one space; a video
  scores as its best frame.
- **Transcript:** Whisper large-v3 transcribes speech in any language; bge-m3 (multilingual)
  matches the English query against it. Silent videos count as "no evidence".
- **Caption:** Qwen3-VL-4B sees the 16 frames together and writes one English paragraph: kind
  of video, setting, people and clothing, what happens, on-screen text. bge-m3 matches the
  query against it.

Each score is standardised per query and added with weights tuned on train: frames 1,
transcript 0.2, caption 1. Code: `src/task2/experts/`, `src/task2/ranking/fusion.py`.

**Stage 2: re-rank.** For each of the top 20, Qwen3-VL-4B sees the candidate's frames and
the query and is asked *"Is this the video they are describing? Answer Yes or No."* The
shortlist is ordered by P(Yes). Unlike the caption, this judgement is made with the query in
view, so it checks the details the query mentions. Code: `src/task2/ranking/rerank.py`.

## Evaluation
Weights are tuned on train only; dev is only reported. Runs are compared with the same paired
tests as Task 1. With 60 dev queries, differences below about 0.07 are rarely significant.

## How we got there
| step | train | dev | change on dev |
|---|---|---|---|
| transcript only | 0.167 | 0.185 | |
| frames only | 0.478 | 0.514 | |
| frames + transcript | 0.491 | 0.531 | +0.018 (p=0.43) |
| + caption | 0.590 | 0.625 | +0.093 (p=0.03) |
| + re-rank top 20 (fused + 2.5 × re-ranker) | 0.765 | 0.835 | +0.211 (p=0.0001) |
| top 20 ordered by re-ranker alone (final) | 0.766 | 0.847 | +0.011 (p=0.63) |

The last two scored 0.778 and 0.767 on Kaggle, the same within noise; the simpler one was kept.

Why re-ranking helps: after stage 1 the right video is in the top 20 for 95% of dev queries
but first for only 53%.

| recall after stage 1 | @1 | @5 | @10 | @20 | @50 |
|---|---|---|---|---|---|
| train | 0.50 | 0.75 | 0.80 | 0.89 | 0.94 |
| dev | 0.53 | 0.75 | 0.85 | 0.95 | 0.98 |

## What each part contributes
Each row changes one thing in the final method (`bash scripts/video_final.sh ablations`).
Removing an expert changes the top 20, and the new candidates are re-ranked too.

| variant | train | change | p | dev | change | p |
|---|---|---|---|---|---|---|
| without the re-ranker | 0.590 | −0.176 | 0.0001 | 0.625 | −0.222 | 0.0002 |
| without frames | 0.741 | −0.026 | 0.18 | 0.770 | −0.077 | 0.025 |
| without caption | 0.720 | −0.046 | 0.13 | 0.767 | −0.079 | 0.046 |
| without transcript | 0.807 | +0.040 | 0.06 | 0.814 | −0.033 | 0.19 |

- The **re-ranker** is the most important part (+0.22 on dev).
- **Frames** and **caption** each add about 0.08 on dev. They find candidates in different
  ways: single frames matched directly, and a description matched as text.
- The **transcript** is unclear (better on train without it, worse on dev). It was kept as the
  only expert that hears speech.

## Limitations
- 16 frames are one every 2 s for a median video but one every 11 s for a 3-minute one.
- The re-ranker sees frames only, not speech.
- Captioner and re-ranker are the same model, so they share blind spots.
