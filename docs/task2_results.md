# Task 2 results

All scores are MRR@10. Train (106 queries) is used to tune the weights; dev (60 queries,
same distribution as test) only to report. Kaggle is the public leaderboard (part of the 176
test queries). "p" is the paired randomisation test against the stated baseline (see
`task2_method.md`).

## Final result
| | train | dev | Kaggle public |
|---|---|---|---|
| final method (`configs/video_final.yaml`) | **0.766** | **0.847** | **0.767** |
| course baselines to beat | | | 0.40 / 0.52 / 0.56 |

## How we got there
| step | train | dev | vs previous step (dev) |
|---|---|---|---|
| random | 0.000 | 0.017 | |
| transcript only | 0.167 | 0.185 | |
| frames only | 0.478 | 0.514 | |
| frames + transcript | 0.491 | 0.531 | +0.018, p=0.43 |
| + caption | 0.590 | 0.625 | +0.093, p=0.03 |
| + re-ranking the top 20 (fused score + 2.5 × re-ranker) | 0.765 | 0.835 | +0.211, p=0.0001 |
| top 20 ordered by the re-ranker alone (final) | 0.766 | 0.847 | +0.011, p=0.63 |

How deep the correct video is after stage 1 (frames + transcript + caption):

| | R@1 | R@5 | R@10 | R@20 | R@50 | R@100 |
|---|---|---|---|---|---|---|
| train | 0.500 | 0.745 | 0.802 | 0.887 | 0.943 | 0.962 |
| dev | 0.533 | 0.750 | 0.850 | 0.950 | 0.983 | 0.983 |

Stage 1 nearly always finds the right video but often not at rank 1, which is why
re-ranking the top 20 helps so much: the ceiling for a perfect re-ranker is 0.95 on dev.

The re-ranking step was first built as fused score + weight × re-ranker score inside the top
20 (weight 2.5, tuned on train). Ordering the top 20 by the re-ranker alone scored the same
on train and dev, so the final method uses that simpler version. On Kaggle public the two
scored 0.778 (weighted) and 0.767 (re-ranker alone), a difference well within the noise of
the public half of the test set.

## What each part contributes
Ablations of the final method (`bash scripts/video_final.sh ablations`): each row changes one
thing and is compared with the full method on the same queries. Removing an expert changes
the top 20, and the new candidates are re-ranked too.

| variant | train | vs full | p | dev | vs full | 95% CI | p |
|---|---|---|---|---|---|---|---|
| final method | 0.766 | | | 0.847 | | | |
| without the re-ranker | 0.590 | −0.176 | 0.0001 | 0.625 | −0.222 | [−0.324, −0.122] | 0.0002 |
| without frames | 0.741 | −0.026 | 0.18 | 0.770 | −0.077 | [−0.148, −0.019] | 0.025 |
| without caption | 0.720 | −0.046 | 0.13 | 0.767 | −0.079 | [−0.158, −0.005] | 0.046 |
| without transcript | 0.807 | +0.040 | 0.06 | 0.814 | −0.033 | [−0.076, +0.000] | 0.19 |

- **The re-ranker** is by far the most important part (+0.22 on dev). Judging each
  candidate with the query in view finds the details that separate near-duplicates.
- **Frames and caption** each add about +0.08 on dev (significant there) and +0.03 to +0.05
  on train (not significant). They build the shortlist from different evidence: single
  frames matched directly, versus a description of all frames matched as text.
- **The transcript** is unclear: removing it helps on train and hurts on dev, neither clearly
  significant. Its weight (0.2) was tuned for stage 1 alone, where it added +0.018 (also not
  significant). It was kept because it is the only expert that hears speech, and about a
  quarter of queries are about what is said.

## Limitations
- 16 evenly spaced frames are about one every 2 s for a median-length video but one every
  11 s for a 3-minute one, so brief moments in long videos can be missed. The number was not
  tuned.
- The re-ranker sees only frames, so queries about what is said rely on stage 1 alone.
- The captioner and the re-ranker are the same model, so they share blind spots.
- Dev has 60 queries; differences below about 0.07 are rarely significant.
