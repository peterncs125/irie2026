"""Ablations of the final Task 2 method: what each expert and the re-ranker contribute.

    uv run python -m src.task2.ablations                     # configs/video_final.yaml

Each variant changes the final config, is scored on train and dev, and is compared with the
full method by a paired test on the same queries (src/significance.py). Removing an expert
changes the fused top 20, so variants with the re-ranker first score their new (query,
candidate) pairs on the GPU (rerank.score_pairs; cached, so only the first run is slow).
Test queries are not touched. The table is printed and saved to runs/<time>_video_ablations/.
"""
import argparse
import copy
import time

import pandas as pd
import yaml

from src.eval import mrr_at_10
from src.paths import RUNS
from src.significance import paired_test
from src.task2 import data
from src.task2.pipeline import fused_scores, reranked_scores, top_k

SPLITS = ["train", "dev"]
# A weight this large lets P(Yes) alone order the top 20; the fused score only breaks ties.
RERANK_ONLY_WEIGHT = 1000.0


def variants(cfg):
    """{name: (description, config, uses re-ranker)}."""
    out = {"full": ("final method", copy.deepcopy(cfg), True),
           "no_rerank": ("without the re-ranker (fusion only)", copy.deepcopy(cfg), False)}
    for expert in cfg["experts"]:
        c = copy.deepcopy(cfg)
        c["experts"] = [e for e in cfg["experts"] if e != expert]
        out[f"without_{expert}"] = (f"without the {expert} expert", c, True)
    c = copy.deepcopy(cfg)
    c["rerank"]["weight"] = RERANK_ONLY_WEIGHT
    out["rerank_only"] = ("top 20 ordered by the re-ranker alone", c, True)
    return out


def per_query_mrr(cfg, rerank, video_ids):
    """{split: pd.Series of MRR@10 per query}."""
    if rerank:
        from src.task2.rerank import score_pairs
        score_pairs(cfg, splits=SPLITS)
        final = reranked_scores(cfg, video_ids, SPLITS)
    else:
        final = fused_scores(cfg, video_ids)
    out = {}
    for split in SPLITS:
        q = data.load_queries(split)
        answers = data.load_answers(split)
        ranks = top_k(final[split], video_ids, q.query_id)
        out[split] = pd.Series({qid: mrr_at_10(r, answers[qid]) for qid, r in ranks.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/video_final.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    video_ids = data.load_video_ids()

    scores = {}
    for name, (desc, c, rerank) in variants(cfg).items():
        print(f"== {name}: {desc}")
        scores[name] = (desc, per_query_mrr(c, rerank, video_ids))
    rows = []
    for name, (desc, s) in scores.items():
        row = {"variant": desc}
        for split in SPLITS:
            a, b = scores["full"][1][split].align(s[split], join="inner")
            diff, lo, hi, p = paired_test(a.to_numpy(), b.to_numpy())
            row |= {f"{split}": round(b.mean(), 3), f"{split} vs full": round(diff, 3),
                    f"{split} 95% CI": f"[{lo:+.3f}, {hi:+.3f}]", f"{split} p": round(p, 4)}
        rows.append(row)
    table = pd.DataFrame(rows)
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_video_ablations"
    out.mkdir(parents=True)
    table.to_csv(out / "table.csv", index=False)
    print(table.to_string(index=False))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
