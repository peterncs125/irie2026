"""Score every clip for a query from CLAP embeddings, and embed query text (cached)."""
import pickle

import numpy as np

from src.paths import CACHE
from src.task1.clap import embed_text
from src.task1.text import query_pieces


class ClipIndex:
    """All window embeddings stacked into one matrix, with clip boundaries.

    Windows of a clip are stored contiguously, so per-clip reductions can use
    np.ufunc.reduceat over `starts`.
    """

    def __init__(self, window_embs):
        self.ids = list(window_embs)
        mats = [window_embs[s] for s in self.ids]
        self.matrix = np.concatenate(mats)  # (n_windows, D), rows are L2-normalised by CLAP
        self.starts = np.cumsum([0] + [len(m) for m in mats[:-1]])
        self.counts = np.array([len(m) for m in mats])

    def clip_scores(self, query_embs, window_agg="max", piece_agg="mean"):
        """query_embs: (n_pieces, D) -> (n_clips,) cosine-similarity scores.

        window_agg: how a clip's windows combine ("max": best-matching 10 s, "mean": overall).
        piece_agg: how the query's text pieces combine ("mean" or "max").
        """
        sims = query_embs @ self.matrix.T  # (n_pieces, n_windows)
        if window_agg == "max":
            per_clip = np.maximum.reduceat(sims, self.starts, axis=1)
        elif window_agg == "mean":
            per_clip = np.add.reduceat(sims, self.starts, axis=1) / self.counts
        else:
            raise ValueError(f"unknown window_agg: {window_agg}")
        return {"mean": per_clip.mean, "max": per_clip.max}[piece_agg](axis=0)

    def top_k(self, scores, k=10):
        return [self.ids[i] for i in np.argsort(-scores)[:k]]


def embed_queries(queries, text_mode, model_loader, tag, rewrite_tag=None):
    """{query_id: (n_pieces, D)} for a DataFrame of queries, cached on disk.

    The cache file is keyed by audio model tag, text mode and (for rewrite modes) the
    rewrite tag, so changing any of them never reuses stale embeddings.
    """
    rewrites = None
    name = f"{tag}_{text_mode}"
    if text_mode.startswith("rewrite"):
        from src.task1.rewrite import load_rewrites
        rewrites = load_rewrites(rewrite_tag)
        name += f"_{rewrite_tag}"
    path = CACHE / "text" / f"{name}.pkl"
    cached = pickle.loads(path.read_bytes()) if path.exists() else {}
    todo = queries[~queries.query_id.isin(cached)]
    if len(todo):
        model = model_loader()
        for r in todo.itertuples():
            rw = rewrites[r.query_id] if rewrites else None
            cached[r.query_id] = embed_text(model, query_pieces(r.title, r.query, text_mode, rw))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cached))
    return {q: cached[q] for q in queries.query_id}
