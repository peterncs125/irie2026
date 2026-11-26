"""Combine several experts' scores into one ranking: a weighted sum of per-query z-scores.

Each expert gives a (n_queries, n_videos) score matrix. Per query, each matrix is standardised
across videos (mean 0, std 1) so experts on different scales can be added. NaN means the expert
has no evidence for that video (e.g. no speech for the transcript expert) and becomes 0 after
standardising, so the video is neither helped nor hurt by that expert.

The first expert has weight 1. Each other expert's weight is chosen from WEIGHT_GRID to
maximise train MRR@10, one expert at a time in config order. Only train answers are used.
"""
import numpy as np

from src.common.eval import mrr_at_10

WEIGHT_GRID = np.round(np.arange(0, 3.01, 0.1), 2)  # an expert can count up to 3x the first one


def zscore(s):
    """Per-row standardisation ignoring NaN; NaN entries become 0."""
    mean = np.nanmean(s, axis=1, keepdims=True)
    std = np.nanstd(s, axis=1, keepdims=True)
    z = (s - mean) / np.where(std > 0, std, 1)
    return np.nan_to_num(z, nan=0.0)


def mean_mrr(score_matrix, video_ids, query_ids, answers):
    ids = np.array(video_ids)
    top = ids[np.argsort(-score_matrix, axis=1)[:, :10]]
    return float(np.mean([mrr_at_10(list(t), answers[q]) for q, t in zip(query_ids, top)]))


def tune_weights(z_by_expert, video_ids, query_ids, answers):
    """{expert: weight}; the first expert is fixed at 1, the others are tuned on train in order."""
    names = list(z_by_expert)
    weights = {n: (1.0 if i == 0 else 0.0) for i, n in enumerate(names)}
    for n in names[1:]:
        best = max(WEIGHT_GRID, key=lambda w: mean_mrr(
            combine(z_by_expert, {**weights, n: w}), video_ids, query_ids, answers))
        weights[n] = float(best)
    return weights


def combine(z_by_expert, weights):
    return sum(weights[n] * z for n, z in z_by_expert.items())
