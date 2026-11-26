"""How deep in the ranking is the correct video? Recall@k of a fusion config's scores.

    uv run python -m src.task2.analysis.recall configs/video_fusion_caption.yaml

Recall@k is the share of queries whose answer is in the top k. If recall@20 is much higher
than recall@1, re-ranking the top 20 can help; if it is low, the experts miss the answer.
"""
import argparse

import numpy as np
import pandas as pd
import yaml

from src.task2 import data
from src.task2.pipeline import fused_scores

KS = [1, 5, 10, 20, 50, 100]


def answer_ranks(score_matrix, video_ids, query_ids, answers):
    """1-based rank of each query's answer in its score row."""
    col = {v: i for i, v in enumerate(video_ids)}
    ranks = []
    for row, q in zip(score_matrix, query_ids):
        ranks.append(int((row > row[col[answers[q]]]).sum()) + 1)
    return np.array(ranks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    video_ids = data.load_video_ids()
    fused = fused_scores(cfg, video_ids)
    rows = []
    for split in ["train", "dev"]:
        q = data.load_queries(split)
        r = answer_ranks(fused[split], video_ids, q.query_id, data.load_answers(split))
        rows.append({"split": split, **{f"R@{k}": round(float((r <= k).mean()), 3) for k in KS},
                     "median rank": int(np.median(r))})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
