"""Learned query adapter: move a query's CLAP text vector towards the sound judges accepted.

The relevance labels show which clips people accepted for a request, including loose
"creative substitutes" no literal description would find. This learns a linear map W
from a query's text vector q to the audio of its relevant clips:

    target(q) = relevance-weighted mean of each relevant clip's best-matching window
    W = argmin ||Q W - T||^2 + lam * ||W - I||^2        (closed form, ridge towards identity)

lam is the only setting: large lam keeps W close to "change nothing", small lam follows
the labels more. With 279 queries and 512 dimensions a full unconstrained W would overfit;
pulling it towards the identity keeps it a small correction.
Train scores are out-of-fold (the map applied to a query never saw that query's labels).
"""
import numpy as np
from sklearn.model_selection import KFold


def _normalise(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def query_vectors(embs, query_ids):
    """(n, D): one normalised vector per query, the mean of its text pieces."""
    return _normalise(np.stack([embs[q].mean(axis=0) for q in query_ids]))


def targets(Q, query_ids, qrels, index):
    """(n, D) normalised target per query; rows for queries without positives are zero."""
    pos = {s: i for i, s in enumerate(index.ids)}
    T = np.zeros_like(Q)
    for qi, q in enumerate(query_ids):
        for s, rel in qrels.get(q, {}).items():
            if rel > 0:
                c = pos[s]
                w = index.matrix[index.starts[c]:index.starts[c] + index.counts[c]]
                T[qi] += rel * w[np.argmax(w @ Q[qi])]  # the part of the clip that matches
    has = np.linalg.norm(T, axis=1) > 0
    T[has] = _normalise(T[has])
    return T


def fit(Q, T, lam):
    """Closed-form ridge towards the identity: (Q'Q + lam I)^-1 (Q'T + lam I)."""
    keep = np.linalg.norm(T, axis=1) > 0
    Q, T = Q[keep], T[keep]
    eye = np.eye(Q.shape[1])
    return np.linalg.solve(Q.T @ Q + lam * eye, Q.T @ T + lam * eye)


def adapt(Q, W):
    return _normalise(Q @ W)


def out_of_fold(Q, T, lam, n_folds=5, seed=0):
    """Adapted vectors for every row of Q, each from a map fitted without that row."""
    out = np.zeros_like(Q)
    for tr, held in KFold(n_folds, shuffle=True, random_state=seed).split(Q):
        out[held] = adapt(Q[held], fit(Q[tr], T[tr], lam))
    return out


def adapted_vectors(index, embs_by_split, qids_by_split, qrels, lam, n_folds=5, seed=0):
    """{split: (n, D)}: out-of-fold for train, a map fitted on all train for other splits."""
    Q_train = query_vectors(embs_by_split["train"], qids_by_split["train"])
    T_train = targets(Q_train, qids_by_split["train"], qrels, index)
    W_all = fit(Q_train, T_train, lam)
    out = {}
    for split, qids in qids_by_split.items():
        if split == "train":
            out[split] = out_of_fold(Q_train, T_train, lam, n_folds, seed)
        else:
            out[split] = adapt(query_vectors(embs_by_split[split], qids), W_all)
    return out
