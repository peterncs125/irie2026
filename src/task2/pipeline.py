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


def expert_scores(name, queries, video_ids, cfg):
    """(n_queries, n_videos) scores of one expert."""
    if name == "frames":
        from src.task2.frames import scores
        return scores(queries, video_ids)
    if name == "transcript":
        from src.task2.transcript_index import scores
        return scores(queries, video_ids, cfg["whisper_model"])
    if name == "caption":
        from src.task2.caption_index import scores
        return scores(queries, video_ids, cfg["caption_tag"])
    raise ValueError(f"unknown task2 expert: {name}")


def fused_scores(cfg, video_ids):
    """{split: (n_queries, n_videos) fused scores}: weighted sum of per-query z-scores, weights
    tuned on train answers only (or taken from cfg["weights"])."""
    from src.task2.fusion import combine, tune_weights, zscore
    queries = {s: data.load_queries(s) for s in SPLITS}
    z = {s: {n: zscore(expert_scores(n, queries[s], video_ids, cfg)) for n in cfg["experts"]} for s in SPLITS}
    weights = cfg.get("weights") or tune_weights(z["train"], video_ids, queries["train"].query_id,
                                                 data.load_answers("train"))
    cfg["weights_used"] = weights  # run.py saves cfg after the run, so the weights are logged
    print("weights:", weights)
    return {s: combine(z[s], weights) for s in SPLITS}


def run_fusion(cfg, video_ids):
    fused = fused_scores(cfg, video_ids)
    return {s: top_k(fused[s], video_ids, data.load_queries(s).query_id) for s in SPLITS}


def reranked_scores(cfg, video_ids, splits=SPLITS):
    """{split: final scores}: fusion, then the top-k candidates re-ordered with the VLM
    re-ranker's P(Yes) (rerank.py). The re-ranker's weight is tuned on train answers only (or
    taken from cfg["rerank"]["weight"]), so `splits` must include "train" when tuning."""
    from src.task2.fusion import WEIGHT_GRID, mean_mrr
    from src.task2.rerank import DEFAULT_MODEL, load_rerank, rerank_scores, rerank_tag
    rcfg = cfg["rerank"]
    fused = fused_scores(cfg, video_ids)
    queries = {s: data.load_queries(s) for s in splits}
    p_yes = load_rerank([q for s in splits for q in queries[s].query_id], rerank_tag(rcfg.get("model", DEFAULT_MODEL)))

    def final(split, w):
        return rerank_scores(fused[split], video_ids, queries[split].query_id, p_yes, rcfg["top_k"], w)

    weight = rcfg.get("weight")
    if weight is None:
        answers = data.load_answers("train")
        weight = float(max(WEIGHT_GRID, key=lambda w: mean_mrr(final("train", w), video_ids,
                                                                 queries["train"].query_id, answers)))
    cfg["rerank_weight_used"] = weight
    print("re-ranker weight:", weight)
    return {s: final(s, weight) for s in splits}


def run_rerank(cfg, video_ids):
    final = reranked_scores(cfg, video_ids)
    return {s: top_k(final[s], video_ids, data.load_queries(s).query_id) for s in SPLITS}


def run(cfg):
    """Returns {split: {query_id: [video_ids, best first]}}."""
    method, video_ids = cfg["method"], data.load_video_ids()
    if method == "fusion":
        return run_fusion(cfg, video_ids)
    if method == "rerank":
        return run_rerank(cfg, video_ids)
    out = {}
    for split in SPLITS:
        queries = data.load_queries(split)
        if method == "random":
            out[split] = rank_random(queries.query_id, video_ids, cfg.get("seed", 0))
        elif method in ("transcript", "frames", "caption"):
            out[split] = top_k(expert_scores(method, queries, video_ids, cfg), video_ids, queries.query_id)
        else:
            raise ValueError(f"unknown task2 method: {method}")
    return out
