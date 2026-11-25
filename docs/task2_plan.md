# Task 2 plan: text → short video

Status: draft, before any experiments. Course baselines: MRR@10 0.40 / 0.52 / 0.56; the best
teams on the public leaderboard report 0.60–0.90.

## The data
- **Corpus:** 3,193 vertical videos (7.2 GB). Median length 35 s, 90% under 71 s, max 3 min.
  The files carry no titles or other metadata, so every signal comes from frames, speech and sound.
- **Speech** (Whisper large-v3 transcripts, `cache/video/transcripts_large-v3/`): English 1,561,
  Japanese 299, Chinese 288, Hindi 182, a few others. About a third of the videos have no speech
  (empty transcript, which Whisper labels as "nn").
- **Queries:** one sentence, median ~20 words, similar across splits. Exactly one correct video
  per query. Train 106, dev 60 (same distribution as test), test 176. A third of dev/test
  queries come from video categories absent from train.
- **What queries rely on** (rough read of dev): mostly what is seen (a cat knocks over coffee,
  dashcam crashes, Minecraft builds); about a quarter on what is said (explainers, legal tips),
  some not in English; a few on on-screen text or sounds (a sneeze, a song, a ringtone).
- **Many near-duplicate topics:** several hydraulic-press, countryball, Rubik's cube,
  latte-art, pottery-fail and VTuber videos. Finding the topic is easy; picking the right
  video inside it depends on details ("the kid in orange", "a tattoo on his right hand").

## Evaluation
- MRR@10 on train (for tuning) and dev (for reporting). Test only through Kaggle.
- Dev has 60 queries, so one score has a standard error of about ±0.05. Every comparison is a
  paired test on the same queries (`src/significance.py`), and only clear wins are kept.
- Anything learned from labels is trained on train only, or out-of-fold over train.

## Phases
**0. Harness.** MRR@10 evaluation, random baseline, transcript-only baseline.

**1. Experts.** Each gives one score per (query, video) and is cached.

| expert | idea | covers |
|---|---|---|
| transcript → bge-m3 | multilingual text match against the speech | spoken content, any language |
| frames → image-text model (SigLIP 2 or PE-Core) | 8–16 frames per video, video score = best frame | what is seen |
| PE-AV large (already used in Task 1) | video and audio in one model | what is seen and heard |
| VLM caption (Qwen2.5-VL-7B) → bge-m3 | an English description of scene, people, actions and on-screen text | details, on-screen text |

The VLM captions are the slowest step (estimated 3–5 h); time it on 50 videos first.

**2. Fusion.** Standardise each score per query, combine with weights learned on train
(logistic regression as in Task 1, or a weighted sum given only 106 queries). Ablate each
expert on dev.

**3. Re-ranking.** The likely largest gain, because of the near-duplicates: for the top ~20
candidates, an open VLM (frames) or a text LLM (caption + transcript) judges whether the video
matches the query, and its yes-probability re-orders the list or becomes one more score.

**Not planned unless needed:** query rewriting. Unlike Task 1's forum posts, these queries
already describe what is seen.

## Candidate research question (undecided)
"Direct cross-modal embedding versus describe-then-match as text: which works better, and are
they complementary?" Both tasks contain both kinds: in Task 1, CLAP / PE-AV versus caption
matching; in Task 2, frame embeddings / PE-AV versus captions and transcripts.

## Rules to keep in mind
Open models only, fully automated, no online lookups, and no attempt to identify the source of
any video.
