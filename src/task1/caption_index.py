"""Text-to-text matching between queries and clip captions with a long-input text embedder.

bge-m3 reads up to 8,192 tokens, so whole forum posts are embedded, unlike CLAP's
77-token text encoder. A clip's document is its segment captions joined together.
Embeddings are cached in cache/text/ keyed by embedder, caption tag and text kind.
"""
import pickle

import numpy as np

from src.device import pick_device
from src.paths import CACHE
from src.task1.text import clean

DEFAULT_EMBEDDER = "BAAI/bge-m3"
MAX_TOKENS = 1024  # well above the longest query (446 words); caps memory per batch

_model = None


def _embedder(name):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(name, device=pick_device())
        _model.max_seq_length = MAX_TOKENS
    return _model


def _cached_embed(key, texts_by_id, embedder):
    """{id: L2-normalised vector}, computing only ids missing from cache/text/<key>.pkl."""
    path = CACHE / "text" / f"{key}.pkl"
    cached = pickle.loads(path.read_bytes()) if path.exists() else {}
    todo = [i for i in texts_by_id if i not in cached]
    if todo:
        vecs = _embedder(embedder).encode([texts_by_id[i] for i in todo], batch_size=16,
                                          normalize_embeddings=True, show_progress_bar=True)
        cached.update(zip(todo, vecs))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cached))
    return np.stack([cached[i] for i in texts_by_id])


def embed_clip_docs(captions, caption_tag, embedder=DEFAULT_EMBEDDER):
    """captions: {sound_id: [caption, ...]} -> (n_clips, D) in the same order."""
    docs = {s: " ".join(c) for s, c in captions.items()}
    return _cached_embed(f"{embedder.split('/')[-1]}_captions_{caption_tag}", docs, embedder)


def embed_query_texts(texts_by_qid, kind, embedder=DEFAULT_EMBEDDER):
    """texts_by_qid: {query_id: text}; kind names the text variant for the cache key."""
    return _cached_embed(f"{embedder.split('/')[-1]}_queries_{kind}", texts_by_qid, embedder)


def post_text(title, query):
    return clean(f"{title}. {query}")


def embed_requests(requests, clip_ids, tag, embedder=DEFAULT_EMBEDDER):
    """requests: {sound_id: [text, ...]} -> (matrix (n_texts, D), owner (n_texts,) clip index).

    Rows of one clip are contiguous and in clip_ids order, so per-clip reductions can use
    np.ufunc.reduceat over the clip start positions.
    """
    texts = {f"{s}#{i}": t for s in clip_ids for i, t in enumerate(requests[s])}
    matrix = _cached_embed(f"{embedder.split('/')[-1]}_d2q_{tag}", texts, embedder)
    owner = np.array([ci for ci, s in enumerate(clip_ids) for _ in requests[s]])
    return matrix, owner


def max_and_mean_per_clip(sims, owner):
    """sims: (n_queries, n_texts) -> per-clip max and mean, each (n_queries, n_clips)."""
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    counts = np.diff(np.r_[starts, len(owner)])
    return np.maximum.reduceat(sims, starts, axis=1), np.add.reduceat(sims, starts, axis=1) / counts
