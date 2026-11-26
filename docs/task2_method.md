# Task 2 method: text → short video retrieval

## The problem
Each query is one sentence (median ~20 words) describing a single short video, for example
"a big orange cat sitting behind a computer monitor knocks a cup of coffee all over the woman
working at the desk". For each of 176 test queries we rank 3,193 vertical videos (median 35 s,
at most 3 min, no titles or other metadata). Scoring is MRR@10: 1 / rank of the one correct
video if it is in the top 10, else 0. We have 106 labelled training queries and 60 labelled
dev queries drawn from the same distribution as the test set.

What makes it hard:
- Most queries describe what is seen, about a quarter what is said (some in Chinese, Japanese
  or Hindi), and a few on-screen text or sounds. A third of the videos have no speech.
- The corpus has many near-duplicates by topic (several hydraulic-press, countryball,
  Rubik's cube or latte-art videos). Finding the topic is easy; picking the right video
  within it depends on details such as clothing or what happens at the end.

## Overview
The final method (`configs/video_final.yaml`) has two stages.

```
                ┌─► 16 frames ──► SigLIP 2 (best frame) ──────────┐
video ──────────┼─► Whisper transcript ──► bge-m3 ────────────────┼─► fused score ─► top 20 ─► Qwen3-VL: "is this the video?" ─► ranking
                └─► 16 frames ──► Qwen3-VL caption ──► bge-m3 ────┘
```

### Stage 1: three experts find a shortlist
Each expert scores every (query, video) pair in its own way:
- **Frames.** 16 frames per video, one from the middle of each sixteenth of the video.
  SigLIP 2 (`google/siglip2-so400m-patch16-384`) embeds images and text in a shared space;
  a video scores as its best-matching frame.
- **Transcript.** Whisper large-v3 transcribes the speech in any language. bge-m3, a
  multilingual text embedder, matches the English query against it directly, without
  translation. Videos without speech count as "no evidence", not as a bad match.
- **Caption.** Qwen3-VL-4B-Instruct sees the same 16 frames together, with their timestamps,
  and writes one English paragraph: the kind of video, the setting, the people and their
  clothing, what happens in order, and on-screen text (quoted and translated). bge-m3 matches
  the query against this paragraph.

Per query, each expert's scores are standardised across all videos (mean 0, standard
deviation 1) and added with weights: frames 1, transcript 0.2, caption 1. The weights are
chosen from a grid (0 to 3 in steps of 0.1) to maximise MRR@10 on the training queries.
Code: `src/task2/frames.py`, `transcript_index.py`, `caption_video.py`, `caption_index.py`,
`fusion.py`.

### Stage 2: a vision-language model checks the shortlist
Stage 1 has the correct video in its top 20 for 95% of dev queries, but ranks it first for
only about half. So for each of the top 20 candidates, Qwen3-VL-4B (the same model as the
captioner) sees the candidate's 16 frames together with the query and is asked: *Is this the
video they are describing? Answer Yes or No.* The score is the probability of "Yes" relative
to "No" at the answer position, from one forward pass with no text generated. Unlike the
caption, this judgement is made with the query in view, so it can check exactly the details
the query mentions. The re-ranker sees frames only, not the transcript.

The shortlist is then ordered by this probability alone; videos outside the top 20 keep
their stage 1 order below them. (Adding the fused score back in, with a weight tuned on
train, scored the same, so the simpler version was kept.) Code: `src/task2/rerank.py`.

## Evaluation protocol
- **No test labels anywhere.** The two expert weights are tuned on the 106 training queries; dev
  is used only to report. Test queries are only scored through Kaggle.
- **Paired significance tests.** Two runs are compared on the same queries with a paired
  randomisation test (10,000 sign flips) and a bootstrap 95% interval of the mean difference
  (`src/significance.py`). With 60 dev queries one MRR value has a standard error of about
  ±0.05, so only large differences are significant.
- No video metadata exists, and no attempt is made to identify a video's source.
