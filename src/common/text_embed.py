"""Cached text embeddings with bge-m3, a multilingual embedder that reads long inputs.

Used by both tasks to match queries against text describing an item (audio captions, video
transcripts and captions). Embeddings are cached in cache/text/<key>.pkl per text id, so each
text is embedded once.
"""
import pickle

import numpy as np

from src.common.device import pick_device
from src.common.paths import CACHE

DEFAULT_EMBEDDER = "BAAI/bge-m3"
# bge-m3 accepts up to 8,192 tokens; 1,024 covers the longest query and caption and most
# transcripts while capping memory per batch. Longer texts are truncated.
MAX_TOKENS = 1024

_models = {}


def _embedder(name):
    if name not in _models:
        from sentence_transformers import SentenceTransformer
        _models[name] = SentenceTransformer(name, device=pick_device())
        _models[name].max_seq_length = MAX_TOKENS
    return _models[name]


def cached_embed(key, texts_by_id, embedder=DEFAULT_EMBEDDER):
    """(n, D) L2-normalised vectors in the order of texts_by_id, computing only ids missing
    from cache/text/<key>.pkl."""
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
