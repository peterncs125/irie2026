# Task 1 results

All scores are nDCG@10 on the 279 training queries (out-of-fold where anything is learned),
unless marked Kaggle (public leaderboard, half of the 200 test queries). "p" is the paired
randomisation test against the stated baseline (see `task1_method.md`).

## Final result
| | train | Kaggle public |
|---|---|---|
| final method (`configs/audio_final.yaml`) | **0.346** | **0.345** |
| course baselines to beat | | 0.19 / 0.28 / 0.33 |

## How we got there
| step | train | Kaggle |
|---|---|---|
| random | 0.003 | |
| one audio model (CLAP), title only | 0.095 | |
| one audio model (CLAP), title + body | 0.173 | |
| + LLM rewrite, read together with the post | 0.214 | |
| + learned combination of several scores (CLAP, caption matching, ...) | 0.256 | 0.255¹ |
| + adapter for CLAP | 0.267 | |
| + PE-AV as a second audio model | 0.301 | 0.278 |
| + CLAP music/speech and Audio Flamingo 3 captions | 0.326 | 0.317 |
| + an adapter for every audio model | 0.349 | |
| final clean-up (same three scores per audio model, reference audio removed) | 0.346 | 0.345 |

¹ The submitted run also had an LLM re-ranker on top, with the same training score (0.256).

## What each mechanism contributes
Group ablations of the final method (`bash scripts/audio_final.sh ablations`): each row
removes one group of scores and is compared with the full method on the same queries.

| removed | nDCG@10 | change | 95% CI | p |
|---|---|---|---|---|
| nothing (final method) | 0.346 | | | |
| 1. LLM rewrite (experts read only the post) | 0.301 | −0.045 | [−0.063, −0.027] | 0.0001 |
| 2. all experts except CLAP | 0.226 | −0.120 | [−0.146, −0.095] | 0.0001 |
| 2. PE-AV | 0.311 | −0.035 | [−0.050, −0.021] | 0.0001 |
| 2. caption matching | 0.325 | −0.021 | [−0.037, −0.006] | 0.007 |
| 2. CLAP | 0.337 | −0.010 | [−0.021, +0.001] | 0.09 |
| 2. CLAP music/speech | 0.340 | −0.006 | [−0.018, +0.007] | 0.35 |
| 3. adapters | 0.322 | −0.024 | [−0.040, −0.008] | 0.003 |

- **Several experts** is the most important mechanism: a single model loses a third of the
  score. PE-AV adds the most of any single expert, although alone it is weaker than CLAP
  (0.165 vs 0.188 with the rewrite): it catches what the others miss. The two CLAP versions
  can partly stand in for each other, so removing one at a time is not significant.
  The variant without CLAP music/speech (`configs/audio_final_no_msa.yaml`, 11 scores) was
  also submitted: Kaggle public 0.323 vs 0.345 for the full method. That gap is within the
  public half's noise (about ±0.03 on ~100 queries), but it points the same way as on train,
  so the full method stays the final one.
- **Reading the request** with an LLM rewrite is worth +0.045.
- **Learning from labels** through adapters is worth +0.024.

## Findings along the way
Each line is one controlled comparison (CLAP with rewrite + post = 0.214 unless stated).

**Query text**
- Rewrite + post beats the post alone: 0.214 vs 0.173 (+0.041, p=0.0001). The rewrite alone
  is not significantly better than the post (0.188, p=0.26): the two complement each other.
- CLAP reads at most 77 tokens, so 47% of posts are cut off. Feeding it the whole post in
  77-token pieces is worse, not better: 0.150 vs 0.173 (−0.023, p=0.002). The tail of a post
  is mostly chatter; truncation is not the bottleneck.
- A rewrite model 4× larger (Qwen2.5-32B in 4-bit) did not help: 0.220 vs 0.214 (p=0.50) with
  CLAP, 0.331 vs 0.349 in the combination (p=0.08), and no gain on queries naming films or
  games (0.118 vs 0.120). Rewrite prompts with more or fewer instructions also made no
  significant difference (±0.007).

**Experts**
- Text matching against captions is weak alone (0.113) but adds to the combination.
- Captions describing what is heard work; captions asked to say how a sound designer would
  use the sound were much vaguer (caption-matching score 0.09 vs 0.25 on 100 queries, p=0.0001).
- Adding experts helped only when they differ: PE-AV large +0.034 (p=0.0005), CLAP
  music/speech +0.018 (p=0.002), Audio Flamingo 3 captions +0.016 (p=0.02); PE-AV base
  (+0.008, p=0.17), another CLAP checkpoint (+0.005, p=0.51) and a second text embedder
  (+0.003, p=0.63) did not.

**Learning from labels**
- The adapter alone lifts CLAP from 0.214 to 0.230 (p=0.0004); fine-tuning CLAP's text
  encoder on the labels lifts it to 0.244 (p=0.0001), but adds nothing on top of the
  adapters in the combination. Pre-training that encoder on ~11,000 LLM-written
  pseudo-requests (no labels at all) reached 0.239 (not tested for significance), but adding
  fine-tuning on top still ended at 0.244.
- Reference audio (clips relevant to similar training queries) added nothing once adapters
  were present (−0.001, p=0.75) and was removed.

## What did not help
| idea | result |
|---|---|
| translating between user and item language through captions (rewrite vs captions, LLM pseudo-requests per clip) | 0.09–0.12, no better than plain caption matching (0.113) |
| pseudo-relevance feedback from the top clips | +0.006 at best, not significant |
| prior for clips that were often relevant in training | +0.003, not significant |
| an LLM re-ranking the top 20 from captions | 0.256 vs 0.245 (+0.011), not tested for significance |
| an audio LLM (Qwen2-Audio) listening to the top 20 and judging them | alone 0.189 vs 0.267 (p=0.0001); mixed in, +0.003 |
| a newer audio-text model (PE-AV) instead of CLAP | 0.165 vs 0.188; only useful as an extra expert |
| Qwen3-Omni-30B captioner | does not fit a 20 GB GPU, even in 4-bit |

## Where the method still fails
From the per-query analysis of CLAP with rewrite + post (0.214 overall):
- Queries that name a film, game, show or song score half as much as clear requests
  (0.120 vs 0.266), and a larger LLM did not change that.
- 41% of training queries score 0 with a single model. Inspecting them showed that the
  rewrites are mostly good; the audio models still miss clear matches (e.g. no bell in the
  top 3 for a precise church-bell request), and the judges often accept creative substitutes
  that no literal description finds (e.g. a white-noise machine for "ocean breeze").
- Many generated captions are generic ("sounds of things and mechanisms") or wrong.

The code of every experiment above is kept at git tags `v1-exploration` and `v2-exploration`.
