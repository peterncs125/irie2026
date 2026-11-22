"""Evaluation metrics: nDCG@10 (Task 1, audio) and MRR@10 (Task 2, video).

Both follow the competition READMEs:
- A repeated id in a ranking counts only once (later copies are dropped).
- Ids without a judgment count as relevance 0.
- A query with no ranking scores 0.
"""
import json
import math

import pandas as pd

K = 10


def _dedupe_top_k(ranking, k=K):
    """First k distinct ids, in order."""
    seen, out = set(), []
    for x in ranking:
        if x not in seen:
            seen.add(x)
            out.append(x)
            if len(out) == k:
                break
    return out


def ndcg_at_10(ranking, rels):
    """nDCG@10 with graded relevance.

    ranking: list of ids, best first.
    rels: dict id -> relevance (0/1/2) for the judged ids of this query.
    IDCG is the DCG of the judged ids sorted by relevance, as in the task README.
    """
    dcg = sum(rels.get(x, 0) / math.log2(i + 2) for i, x in enumerate(_dedupe_top_k(ranking)))
    ideal = sorted(rels.values(), reverse=True)[:K]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_10(ranking, answer):
    """1 / rank of the single correct id if it is in the top 10, else 0."""
    top = _dedupe_top_k(ranking)
    return 1.0 / (top.index(answer) + 1) if answer in top else 0.0


def load_audio_qrels(path):
    """train/qrels.csv -> {query_id: {sound_id: relevance}}."""
    df = pd.read_csv(path)
    qrels = {}
    for qid, sid, rel in df[["query_id", "sound_id", "relevance"]].itertuples(index=False):
        qrels.setdefault(qid, {})[sid] = int(rel)
    return qrels


def load_video_answers(path):
    """queries/{train,dev}.jsonl -> {query_id: answer video_id}."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["query_id"]: r["answer"] for r in rows}


def evaluate(rankings, labels, metric):
    """Mean score over every labelled query.

    rankings: {query_id: [ids, best first]}.
    labels: qrels dict (for ndcg) or answers dict (for mrr).
    metric: "ndcg@10" or "mrr@10".
    Returns (mean, {query_id: score}).
    """
    metrics = {"ndcg@10": ndcg_at_10, "mrr@10": mrr_at_10}
    if metric not in metrics:
        raise ValueError(f"unknown metric {metric!r}; expected one of {list(metrics)}")
    fn = metrics[metric]
    per_query = {q: fn(rankings.get(q, []), lab) for q, lab in labels.items()}
    mean = sum(per_query.values()) / len(per_query) if per_query else 0.0
    return mean, per_query
