"""Learned fusion: a logistic regression that weighs the features of a (query, clip) pair.

Training rows come from train/qrels.csv: every judged clip (relevance 1/2 = positive,
0 = negative, i.e. hard negatives) plus a few random unjudged clips per query as easy
negatives. Positives are weighted by their relevance grade.
Each feature is z-scored across the corpus per query before use, so the learned weights
compare score shapes rather than each model's raw scale.

Train scores are out-of-fold: queries are split into folds, and each fold is scored by a
model fitted on the other folds only, so no query is ranked by a model that saw its labels.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


def zscore_rows(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-9)


def stack_features(feats, names):
    """{name: (nq, nc)} -> (nq, nc, n_features), each feature z-scored per query."""
    return np.stack([zscore_rows(feats[n]) for n in names], axis=-1)


def training_rows(X, qids, qrels, clip_pos, n_neg, rng):
    """X: (nq, nc, nf). Returns rows, labels, sample weights for the given queries."""
    rows, ys, ws = [], [], []
    for qi, q in enumerate(qids):
        judged = qrels.get(q, {})
        for sid, rel in judged.items():
            rows.append(X[qi, clip_pos[sid]])
            ys.append(int(rel > 0))
            ws.append(float(max(rel, 1)))
        unjudged = np.setdiff1d(np.arange(X.shape[1]), [clip_pos[s] for s in judged])
        for ci in rng.choice(unjudged, size=min(n_neg, len(unjudged)), replace=False):
            rows.append(X[qi, ci])
            ys.append(0)
            ws.append(1.0)
    return np.array(rows), np.array(ys), np.array(ws)


def fit(X, qids, qrels, clip_pos, n_neg=20, C=1.0, seed=0):
    rows, ys, ws = training_rows(X, qids, qrels, clip_pos, n_neg, np.random.default_rng(seed))
    return LogisticRegression(C=C, max_iter=1000).fit(rows, ys, sample_weight=ws)


def predict(model, X):
    """(nq, nc, nf) -> (nq, nc) scores (higher = more likely relevant)."""
    nq, nc, nf = X.shape
    return model.decision_function(X.reshape(-1, nf)).reshape(nq, nc)


def out_of_fold_scores(X, qids, qrels, clip_pos, n_folds=5, seed=0, **fit_kw):
    """Scores for every train query from a model that never saw that query's labels."""
    qids = list(qids)
    scores = np.zeros(X.shape[:2])
    for train_idx, held_idx in KFold(n_folds, shuffle=True, random_state=seed).split(qids):
        model = fit(X[train_idx], [qids[i] for i in train_idx], qrels, clip_pos, seed=seed, **fit_kw)
        scores[held_idx] = predict(model, X[held_idx])
    return scores
