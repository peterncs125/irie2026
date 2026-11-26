# Task 2 results

All scores are MRR@10. Train (106 queries) is used to tune the weights; dev (60 queries,
same distribution as test) only to report. Kaggle is the public leaderboard (part of the 176
test queries). "p" is the paired randomisation test against the stated baseline (see
`task2_method.md`).

## Final result
| | train | dev | Kaggle public |
|---|---|---|---|
| final method (`configs/video_final.yaml`) | **0.765** | **0.835** | **0.778** |
| course baselines to beat | | | 0.40 / 0.52 / 0.56 |

## How we got there
| step | train | dev | vs previous step (dev) |
|---|---|---|---|
| random | 0.000 | 0.017 | |
| transcript only | 0.167 | 0.185 | |
| frames only | 0.478 | 0.514 | |
| frames + transcript | 0.491 | 0.531 | +0.018, p=0.43 |
| + caption | 0.590 | 0.625 | +0.093, p=0.03 |
| + re-ranking the top 20 | 0.765 | 0.835 | +0.211, p=0.0001 |

How deep the correct video is after stage 1 (frames + transcript + caption):

| | R@1 | R@5 | R@10 | R@20 | R@50 | R@100 |
|---|---|---|---|---|---|---|
| train | 0.500 | 0.745 | 0.802 | 0.887 | 0.943 | 0.962 |
| dev | 0.533 | 0.750 | 0.850 | 0.950 | 0.983 | 0.983 |

Stage 1 nearly always finds the right video but often not at rank 1, which is why
re-ranking the top 20 helps so much: the ceiling for a perfect re-ranker is 0.95 on dev.

## What each part contributes
Ablations of the final method (`bash scripts/video_final.sh ablations`): each row changes one
thing and is compared with the full method on the same queries. Removing an expert changes
the top 20, and the new candidates are re-ranked too.

| variant | train | vs full | p | dev | vs full | 95% CI | p |
|---|---|---|---|---|---|---|---|
| final method | 0.765 | | | 0.835 | | | |
| without the re-ranker | 0.590 | −0.174 | 0.0001 | 0.625 | −0.211 | [−0.296, −0.125] | 0.0001 |
| without frames | 0.729 | −0.036 | 0.02 | 0.761 | −0.075 | [−0.143, −0.017] | 0.02 |
| without caption | 0.721 | −0.043 | 0.18 | 0.767 | −0.068 | [−0.161, +0.021] | 0.16 |
| without transcript | 0.797 | +0.033 | 0.09 | 0.806 | −0.030 | [−0.077, +0.009] | 0.25 |
| top 20 ordered by the re-ranker alone | 0.766 | +0.002 | 0.93 | 0.847 | +0.011 | [−0.034, +0.058] | 0.63 |

- **The re-ranker** is by far the most important part (+0.21 on dev). Judging each
  candidate with the query in view finds the details that separate near-duplicates.
- **Frames** are the only expert that is significant on both splits.
- **The caption** added +0.093 before re-ranking, but only about +0.07 (not significant)
  after it. The re-ranker is the same model looking at the same frames, so the two overlap.
- **The transcript** is unclear: removing it helps on train and hurts on dev, neither
  significantly. Its weight was tuned for stage 1 alone (where it added +0.018, also not
  significant), and the method was frozen without re-tuning it.
- **The fused score inside the top 20** adds nothing measurable: ordering the shortlist by
  the re-ranker alone scores the same. Stage 1's role is to build the shortlist.

## Limitations
- 16 evenly spaced frames are about one every 2 s for a median-length video but one every
  11 s for a 3-minute one, so brief moments in long videos can be missed. The number was not
  tuned.
- The re-ranker sees only frames, so queries about what is said rely on stage 1 alone.
- The captioner and the re-ranker are the same model, so they share blind spots.
- Dev has 60 queries; differences below about 0.07 are rarely significant.
