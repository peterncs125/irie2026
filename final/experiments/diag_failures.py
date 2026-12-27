"""Where does the Task 1 ranker lose its points? Training queries, out-of-fold scores of the final method.

    uv run python diag_failures.py <output_folder>

For every training query it records where the relevant clips sit in the full ranking (not only the
top 10), under the learned combination and under each single score. From that:
  1. queries by the rank of their best relevant clip: a ranking problem (it is close, 11-50) or a
     retrieval problem (no score brings it near the top);
  2. the ceiling of a perfect re-ranker that may only reorder the top K clips;
  3. the same split by a keyword type of the post (film/game/song words, links).
Only query ids and numbers are written, no text.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.eval import ndcg_at_10
from src.common.paths import ROOT
from src.task1 import data
from src.task1.learning import ltr
from src.task1.learning.features import FeatureBuilder

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
names = cfg["features"]
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
MEDIA = re.compile(r"\b(movie|film|game|show|song)s?\b", re.I)  # the keyword rule of the report
LINK = re.compile(r"https?://\S+|www\.\S+")

fb = FeatureBuilder(cfg)
clip_ids = fb.clip_ids
pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
train = data.load_queries("train")
ids = train.query_id.tolist()
feats = fb.build(train, names)
X = ltr.stack_features(feats, names)
fused = ltr.out_of_fold_scores(X, ids, qrels, pos, n_folds=L["folds"], seed=L["seed"], C=L["C"], n_neg=L["n_neg"])
singles = [n for n in names if n != "log_duration"]


def ranks(scores):
    """1-based rank of every clip, best first."""
    out = np.empty(len(scores), dtype=int)
    out[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
    return out


KS = (10, 20, 50, 100, 200)
rows = []
for qi, r in enumerate(train.itertuples()):
    rels = qrels.get(r.query_id, {})
    rel_pos = np.array([pos[s] for s, v in rels.items() if v > 0], dtype=int)
    if len(rel_pos) == 0:
        continue
    rk = ranks(fused[qi])
    order = np.argsort(-fused[qi])
    text = f"{r.title} {r.query}"
    row = dict(query_id=r.query_id, n_relevant=len(rel_pos),
               ndcg=ndcg_at_10([clip_ids[i] for i in order[:10]], rels),
               best_rank=int(rk[rel_pos].min()),
               best_rank_any_single=int(min(ranks(feats[n][qi])[rel_pos].min() for n in singles)),
               post_type="link" if LINK.search(text) else "media word" if MEDIA.search(text) else "other",
               words=len(text.split()))
    for k in KS:
        top = [clip_ids[i] for i in order[:k]]
        row[f"relevant_in_top{k}"] = int((rk[rel_pos] <= k).sum())
        # a perfect re-ranker: the top k clips reordered by their true relevance
        row[f"ceiling_top{k}"] = ndcg_at_10(sorted(top, key=lambda s: -rels.get(s, 0))[:10], rels)
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(OUT / "per_query.csv", index=False)

BINS, LABELS = [0, 10, 20, 50, 200, 10**9], ["1-10", "11-20", "21-50", "51-200", "over 200"]


def by_bucket(col, frame):
    b = pd.cut(frame[col], BINS, labels=LABELS)
    t = frame.groupby(b, observed=False).agg(queries=("ndcg", "size"), mean_ndcg=("ndcg", "mean"))
    t["share"] = (t.queries / max(len(frame), 1)).round(3)
    return t.round(3)


lines = [f"{len(df)} training queries with at least one relevant clip; mean nDCG@10 = {df.ndcg.mean():.4f}", ""]
lines += ["1. Rank of the best relevant clip under the learned combination (all queries)", by_bucket("best_rank", df).to_string(), ""]
zero = df[df.ndcg == 0]
lines += [f"2. The {len(zero)} queries that score 0: where is their best relevant clip?",
          "   under the learned combination:", by_bucket("best_rank", zero)[["queries", "share"]].to_string(),
          "   under the best single score (any of the 13):", by_bucket("best_rank_any_single", zero)[["queries", "share"]].to_string(),
          f"   of these, a single score had a relevant clip in its own top 10 for {(zero.best_rank_any_single <= 10).sum()} queries", ""]
ceil = pd.DataFrame({"reorder top K perfectly": [f"top {k}" for k in KS],
                     "mean nDCG@10": [round(df[f"ceiling_top{k}"].mean(), 4) for k in KS],
                     "share of relevant clips inside top K": [round(df[f"relevant_in_top{k}"].sum() / df.n_relevant.sum(), 3) for k in KS]})
lines += [f"3. Ceiling of a perfect re-ranker (now: {df.ndcg.mean():.4f})", ceil.to_string(index=False), ""]
t = df.groupby("post_type").agg(queries=("ndcg", "size"), mean_ndcg=("ndcg", "mean"),
                                share_zero=("ndcg", lambda s: (s == 0).mean()),
                                best_in_top10=("best_rank", lambda s: (s <= 10).mean()),
                                best_in_11_50=("best_rank", lambda s: ((s > 10) & (s <= 50)).mean()),
                                best_beyond_50=("best_rank", lambda s: (s > 50).mean()),
                                ceiling_top50=("ceiling_top50", "mean")).round(3)
lines += ["4. By post type (keyword rule: a link; else a film/game/show/song word; else other)", t.to_string(), ""]
text = "\n".join(lines)
(OUT / "tables.txt").write_text(text)
print(text)
