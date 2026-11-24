"""Score every clip for a query from CLAP embeddings, and embed query text (cached)."""
import pickle

import numpy as np

from src.paths import CACHE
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

    def clip_scores(self, query_embs):
        """query_embs: (n_pieces, D) -> (n_clips,) cosine-similarity scores.

        A clip scores as its best-matching 10 s window (the requested sound is often only
        one part of a long recording); a query with several text pieces averages them.
        """
        sims = query_embs @ self.matrix.T  # (n_pieces, n_windows)
        return np.maximum.reduceat(sims, self.starts, axis=1).mean(axis=0)

    def feedback_scores(self, query_embs, first_scores, k):
        """Pseudo-relevance feedback: (n_clips,) similarity to the sound of the top-k clips.

        Assumes the first ranking's top k are mostly right, and searches again by audio:
        from each top clip take the window that best matches the query (the part that
        made it rank high), average those windows, and score every clip against that
        average. Clips that sound like the top results then rise even if the text
        described them poorly.
        """
        query = query_embs.mean(axis=0)
        windows = []
        for c in np.argsort(-first_scores)[:k]:
            w = self.matrix[self.starts[c]:self.starts[c] + self.counts[c]]
            windows.append(w[np.argmax(w @ query)])
        centroid = np.mean(windows, axis=0)
        return self.clip_scores((centroid / np.linalg.norm(centroid))[None])

    def top_k(self, scores, k=10):
        return [self.ids[i] for i in np.argsort(-scores)[:k]]


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def with_feedback(index, query_embs, first_scores, k, beta):
    """Mix first-pass and feedback scores: (1 - beta) * first + beta * feedback, z-scored."""
    fb = index.feedback_scores(query_embs, first_scores, k)
    return (1 - beta) * zscore(first_scores) + beta * zscore(fb)


def query_texts(queries, text_mode, rewrite_tag=None):
    """{query_id: [text piece, ...]} as fed to the text encoder for this text mode."""
    rewrites = None
    if text_mode.startswith("rewrite"):
        from src.task1.rewrite import load_rewrites
        rewrites = load_rewrites(rewrite_tag)
    return {r.query_id: query_pieces(r.title, r.query, text_mode, rewrites[r.query_id] if rewrites else None)
            for r in queries.itertuples()}


def embed_queries(queries, text_mode, tag, rewrite_tag=None):
    """{query_id: (n_pieces, D)} for a DataFrame of queries, cached on disk.

    `tag` is the audio tag (audio_models.py): it picks the model whose text encoder is used.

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
        from src.task1.audio_models import load_audio_model
        model = load_audio_model(tag)
        for r in todo.itertuples():
            rw = rewrites[r.query_id] if rewrites else None
            cached[r.query_id] = model.embed_text(query_pieces(r.title, r.query, text_mode, rw))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cached))
    return {q: cached[q] for q in queries.query_id}
