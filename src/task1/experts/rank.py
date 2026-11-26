"""Score every clip for a query from audio-text embeddings, and embed query text (cached)."""
import pickle

import numpy as np

from src.common.paths import CACHE
from src.task1.query.text import query_pieces


class ClipIndex:
    """All window embeddings stacked into one matrix, with clip boundaries.

    Windows of a clip are stored contiguously, so per-clip reductions can use
    np.ufunc.reduceat over `starts`.
    """

    def __init__(self, window_embs):
        self.ids = list(window_embs)
        mats = [window_embs[s] for s in self.ids]
        self.matrix = np.concatenate(mats)  # (n_windows, D), rows are L2-normalised
        self.starts = np.cumsum([0] + [len(m) for m in mats[:-1]])
        self.counts = np.array([len(m) for m in mats])

    def clip_scores(self, query_embs):
        """query_embs: (n_pieces, D) -> (n_clips,) cosine-similarity scores.

        A clip scores as its best-matching window (the requested sound is often only
        one part of a long recording); a query with several text pieces averages them.
        """
        sims = query_embs @ self.matrix.T  # (n_pieces, n_windows)
        return np.maximum.reduceat(sims, self.starts, axis=1).mean(axis=0)

    def top_k(self, scores, k=10):
        return [self.ids[i] for i in np.argsort(-scores)[:k]]


def embed_queries(queries, text_mode, tag, rewrite_tag=None):
    """{query_id: (n_pieces, D)} for a DataFrame of queries, cached on disk.

    `tag` is the audio tag (audio_models.py): it picks the model whose text encoder is used.

    The cache file is keyed by audio model tag, text mode and (for rewrite modes) the
    rewrite tag, so changing any of them never reuses stale embeddings.
    """
    rewrites = None
    name = f"{tag}_{text_mode}"
    if text_mode.startswith("rewrite"):
        from src.task1.query.rewrite import load_rewrites
        rewrites = load_rewrites(rewrite_tag)
        name += f"_{rewrite_tag}"
    path = CACHE / "text" / f"{name}.pkl"
    cached = pickle.loads(path.read_bytes()) if path.exists() else {}
    todo = queries[~queries.query_id.isin(cached)]
    if len(todo):
        from src.task1.experts.audio_models import load_audio_model
        model = load_audio_model(tag)
        for r in todo.itertuples():
            rw = rewrites[r.query_id] if rewrites else None
            cached[r.query_id] = model.embed_text(query_pieces(r.title, r.query, text_mode, rw))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cached))
    return {q: cached[q] for q in queries.query_id}
