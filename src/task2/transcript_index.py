"""Match queries against the speech of each video: bge-m3 embeddings of the Whisper transcripts.

bge-m3 is multilingual, so English queries can match Chinese, Japanese or Hindi speech without
translation. About a third of the videos have no speech; their transcripts are empty and their
score is NaN ("no evidence") instead of a similarity to the embedding of an empty string.
Ranking by this score alone puts them last; fusion treats them as neutral.
"""
import numpy as np

from src.task1.experts.caption_index import DEFAULT_EMBEDDER, cached_embed
from src.task2.transcribe import load_transcripts

MIN_CHARS = 2  # shorter transcripts ("", stray punctuation) count as no speech


def scores(queries, video_ids, whisper_model, embedder=DEFAULT_EMBEDDER):
    """(n_queries, n_videos) cosine similarity; videos without speech get NaN."""
    texts = {v: t["text"].strip() for v, t in load_transcripts(video_ids, whisper_model).items()}
    has_speech = np.array([len(texts[v]) >= MIN_CHARS for v in video_ids])
    name = embedder.split("/")[-1]
    docs = cached_embed(f"{name}_transcripts_{whisper_model}",
                        {v: texts[v] for v in np.array(video_ids)[has_speech]}, embedder)
    q = cached_embed(f"{name}_video_queries", dict(zip(queries.query_id, queries["query"])), embedder)
    out = np.full((len(queries), len(video_ids)), np.nan)
    out[:, has_speech] = q @ docs.T
    return out
