"""Task 2 entry point: config -> rankings for every split."""
import numpy as np

from src.random_baseline import rank_random
from src.task2 import data

SPLITS = ["train", "dev", "test"]


def top_k(score_matrix, video_ids, query_ids, k=10):
    """{query_id: [k video ids, best first]} from a (n_queries, n_videos) score matrix."""
    ids = np.array(video_ids)
    order = np.argsort(-score_matrix, axis=1)[:, :k]
    return {q: ids[row].tolist() for q, row in zip(query_ids, order)}


def run(cfg):
    """Returns {split: {query_id: [video_ids, best first]}}."""
    method, video_ids = cfg["method"], data.load_video_ids()
    out = {}
    for split in SPLITS:
        queries = data.load_queries(split)
        if method == "random":
            out[split] = rank_random(queries.query_id, video_ids, cfg.get("seed", 0))
        elif method == "transcript":
            from src.task2.transcript_index import scores
            out[split] = top_k(scores(queries, video_ids, cfg["whisper_model"]), video_ids, queries.query_id)
        elif method == "frames":
            from src.task2.frames import scores
            out[split] = top_k(scores(queries, video_ids), video_ids, queries.query_id)
        else:
            raise ValueError(f"unknown task2 method: {method}")
    return out
