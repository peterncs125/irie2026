"""Reference-audio scores borrowed from similar training queries.

No query comes with its own example audio, but the training queries have judged clips.
For a query q:
  1. find the k training queries whose text is most similar to q (excluding q itself),
  2. take their relevant clips (relevance 1 or 2) as reference audio, weighted by
     query similarity x relevance,
  3. score every corpus clip by cosine similarity to the weighted mean of those
     reference clips.
Only training labels are used. Excluding q itself means a training query is scored
as if its own labels were unknown (leave-one-out), so train scores stay honest.
"""
import numpy as np


def clip_vectors(index):
    """One L2-normalised vector per clip: the mean of its window embeddings."""
    sums = np.add.reduceat(index.matrix, index.starts, axis=0)
    return sums / np.linalg.norm(sums, axis=1, keepdims=True)


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9)


class ReferenceScorer:
    def __init__(self, train_ids, train_embs, qrels, clip_ids, clip_vecs, k):
        """train_embs: (n_train, D) normalised query text embeddings, rows in train_ids order.
        qrels: {train query_id: {sound_id: relevance}}.
        """
        self.train_ids = list(train_ids)
        self.train_embs = train_embs
        self.qrels = qrels
        self.pos = {s: i for i, s in enumerate(clip_ids)}
        self.clip_vecs = clip_vecs
        self.k = k

    def scores(self, query_id, query_emb):
        """(n_clips,) similarity of every clip to the reference centroid of query_id."""
        sims = self.train_embs @ query_emb
        order = [i for i in np.argsort(-sims) if self.train_ids[i] != query_id][: self.k]
        centroid = np.zeros(self.clip_vecs.shape[1])
        for i in order:
            w_query = max(sims[i], 0.0)
            for sid, rel in self.qrels.get(self.train_ids[i], {}).items():
                if rel > 0 and sid in self.pos:
                    centroid += w_query * rel * self.clip_vecs[self.pos[sid]]
        if not centroid.any():
            return np.zeros(len(self.clip_vecs))
        return self.clip_vecs @ (centroid / np.linalg.norm(centroid))


def fuse(text_scores, ref_scores, alpha):
    """alpha * text + (1 - alpha) * reference, after z-scoring each over the corpus.

    The two score types have different spreads, so each is standardised first;
    otherwise alpha would mostly reflect the scale difference rather than the trade-off.
    """
    if not ref_scores.any():
        return text_scores
    return alpha * zscore(text_scores) + (1 - alpha) * zscore(ref_scores)
