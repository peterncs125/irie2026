"""Text-to-text matching between queries and clip captions with bge-m3 (src/common/text_embed.py).

bge-m3 reads long inputs, so whole forum posts are embedded, unlike CLAP's 77-token text
encoder. A clip's document is its segment captions joined together.
"""
from src.common.text_embed import DEFAULT_EMBEDDER, cached_embed
from src.task1.query.text import clean


def embed_clip_docs(captions, caption_tag, embedder=DEFAULT_EMBEDDER):
    """captions: {sound_id: [caption, ...]} -> (n_clips, D) in the same order."""
    docs = {s: " ".join(c) for s, c in captions.items()}
    return cached_embed(f"{embedder.split('/')[-1]}_captions_{caption_tag}", docs, embedder)


def embed_query_texts(texts_by_qid, kind, embedder=DEFAULT_EMBEDDER):
    """texts_by_qid: {query_id: text}; kind names the text variant for the cache key."""
    return cached_embed(f"{embedder.split('/')[-1]}_queries_{kind}", texts_by_qid, embedder)


def post_text(title, query):
    return clean(f"{title}. {query}")
