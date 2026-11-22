"""Task 1 entry point: config -> rankings for every split."""
from src.random_baseline import rank_random
from src.task1 import data

SPLITS = ["train", "test"]


def run(cfg):
    """Returns {split: {query_id: [sound_ids, best first]}}."""
    method = cfg["method"]
    if method == "random":
        ids = data.load_corpus().sound_id.tolist()
        return {s: rank_random(data.load_queries(s).query_id, ids, cfg.get("seed", 0)) for s in SPLITS}
    if method == "clap":
        return run_clap(cfg)
    raise ValueError(f"unknown task1 method: {method}")


def run_clap(cfg):
    """Zero-shot CLAP: cosine similarity between query text and clip windows.

    Config keys: text_mode (title | title_query | chunks), window_agg (max | mean),
    piece_agg (mean | max), audio_tag (which cached audio embeddings to use).
    """
    from src.task1.clap import load_clap
    from src.task1.embed_audio import DEFAULT_TAG, load_window_embeddings
    from src.task1.rank import ClipIndex, embed_queries

    audio_tag = cfg.get("audio_tag", DEFAULT_TAG)
    index = ClipIndex(load_window_embeddings(data.load_corpus().sound_id.tolist(), audio_tag))
    out = {}
    for split in SPLITS:
        queries = data.load_queries(split)
        q_embs = embed_queries(queries, cfg["text_mode"], load_clap, audio_tag)
        out[split] = {
            q: index.top_k(index.clip_scores(e, cfg.get("window_agg", "max"), cfg.get("piece_agg", "mean")))
            for q, e in q_embs.items()
        }
    return out
