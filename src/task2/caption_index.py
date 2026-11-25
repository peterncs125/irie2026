"""Match queries against each video's VLM caption with bge-m3 text embeddings."""
from src.task1.experts.caption_index import DEFAULT_EMBEDDER, cached_embed
from src.task2.caption_video import load_captions


def scores(queries, video_ids, caption_tag, embedder=DEFAULT_EMBEDDER):
    """(n_queries, n_videos) cosine similarity between query and caption."""
    name = embedder.split("/")[-1]
    docs = cached_embed(f"{name}_video_captions_{caption_tag}", load_captions(video_ids, caption_tag), embedder)
    q = cached_embed(f"{name}_video_queries", dict(zip(queries.query_id, queries["query"])), embedder)
    return q @ docs.T
