"""Task 1 entry point: config -> rankings for every split."""
import numpy as np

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

    Config keys:
      text_mode    title | title_query | chunks | rewrite | rewrite+title_query
      rewrite_tag  which cached LLM rewrites to use (rewrite modes only)
      window_agg   max | mean         how a clip's 10 s windows combine
      piece_agg    mean | max         how a query's text pieces combine
      audio_tag    which cached audio embeddings to use
      reference    optional {alpha, k, text_mode}: mix in reference audio from the
                   k most similar train queries (see reference.py); text_mode picks
                   the text used to compare queries (default title_query)
    """
    from src.task1.clap import load_clap
    from src.task1.embed_audio import DEFAULT_TAG, load_window_embeddings
    from src.task1.rank import ClipIndex, embed_queries
    from src.task1.reference import ReferenceScorer, clip_vectors, fuse

    audio_tag = cfg.get("audio_tag", DEFAULT_TAG)
    index = ClipIndex(load_window_embeddings(data.load_corpus().sound_id.tolist(), audio_tag))

    def embed(split, mode):
        return embed_queries(data.load_queries(split), mode, load_clap, audio_tag, cfg.get("rewrite_tag"))

    ref_cfg = cfg.get("reference")
    if ref_cfg:
        ref_mode = ref_cfg.get("text_mode", "title_query")
        if ref_mode.startswith("rewrite") or ref_mode == "chunks":
            raise ValueError("reference.text_mode must give one piece per query (title or title_query)")
        train_q = embed("train", ref_mode)
        scorer = ReferenceScorer(
            train_q.keys(), np.stack([e[0] for e in train_q.values()]), data.load_qrels(),
            index.ids, clip_vectors(index), ref_cfg["k"])

    out = {}
    for split in SPLITS:
        q_embs = embed(split, cfg["text_mode"])
        ref_embs = embed(split, ref_mode) if ref_cfg else None
        out[split] = {}
        for q, e in q_embs.items():
            scores = index.clip_scores(e, cfg.get("window_agg", "max"), cfg.get("piece_agg", "mean"))
            if ref_cfg:
                scores = fuse(scores, scorer.scores(q, ref_embs[q][0]), ref_cfg["alpha"])
            out[split][q] = index.top_k(scores)
    return out
