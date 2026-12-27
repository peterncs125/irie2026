"""Morning comparison: only things that learn nothing new, or one single number, on the 279 training queries.

    uv run python exp4.py <output_folder> [judge.json]

The second-stage ranker with 21 weights gained on the training queries but not on the public
leaderboard, while averaging rankers over rewrites gained the same on both. So this script keeps to
changes that fit (almost) nothing:

  averages (no new parameter)
      models_avg   one ranker per rewriter model (the Kaggle average)
      self_avg     greedy 7B rewrite + every sampled 7B rewrite (rw_samples.py)
      all_avg      the rewriter models + every sampled 7B rewrite
  audio LLM judge (xenc_scores.py), added to a first stage with ONE weight
      judge1_<first>_k<K>  score = z(first stage) + 1 x z(judge) among the first stage's top K: nothing fitted
      judge_<first>_k<K>   the same with the weight chosen from a small grid; for the training score the
                           weight is chosen without the held-out fold (nested), so the estimate is honest

Numbers are 5-fold out-of-fold nDCG@10 on the training queries with a paired test against the first
stage. Every variant writes its test ranking (submission_<variant>.csv).
"""
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold

from src.common.eval import ndcg_at_10
from src.common.paths import CACHE, ROOT
from src.significance import paired_test
from src.task1 import data
from src.task1.learning import ltr
from src.task1.learning.features import FeatureBuilder

OUT = Path(sys.argv[1])
JUDGE = Path(sys.argv[2]) if len(sys.argv) > 2 else None
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7 = cfg["rewrite_tag"]
BASE = list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
AUDIO_TAGS = sorted({n.split("@")[1] for n in BASE if "@" in n})
BIG = {"Qwen4_Q8_v2": "lab", "Qwen38_Q8_v2": "dense", "MuseGlimmer15_30B_Q8_low_v2": "glimmer"}
GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]

clip_ids = data.load_corpus().sound_id.tolist()
clip_pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
all_ids = train_ids + test_ids
scored = [q for q in train_ids if q in qrels]
folds = list(KFold(L["folds"], shuffle=True, random_state=L["seed"]).split(train_ids))


def ready(rw):
    p = CACHE / "text" / "rewrites" / f"{rw}.json"
    if not p.exists() or not all(q in json.loads(p.read_text()) for q in all_ids):
        return False
    for t in AUDIO_TAGS:
        for m in ("rewrite", "rewrite+title_query"):
            f = CACHE / "text" / f"{t}_{m}_{rw}.pkl"
            if not f.exists() or not all(q in pickle.loads(f.read_bytes()) for q in all_ids):
                return False
    return True


SAMPLES = sorted(p.stem for p in (CACHE / "text" / "rewrites").glob(f"{RW7}t*s*.json")
                 if re.fullmatch(re.escape(RW7) + r"t\d+s\d+", p.stem) and ready(p.stem))
MODELS = [RW7] + [rw for rw in BIG if ready(rw)]
print(f"rewriter models: {len(MODELS)}; sampled 7B rewrites: {len(SAMPLES)}", flush=True)


def stage1(rw):
    b = FeatureBuilder(dict(cfg, rewrite_tag=rw))
    x = {s: np.stack([ltr.zscore_rows(v) for v in b.build(Q[s], BASE).values()], axis=-1) for s in ("train", "test")}
    oof = ltr.out_of_fold_scores(x["train"], train_ids, qrels, clip_pos, n_folds=L["folds"], seed=L["seed"], **FIT)
    full = ltr.fit(x["train"], train_ids, qrels, clip_pos, seed=L["seed"], **FIT)
    return oof, ltr.predict(full, x["test"])


def mean_of(parts):
    return np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0)


results, per_query = [], {}


def ndcg_rows(top10):
    """top10: (n_train, 10) clip indices -> per-query nDCG@10 for the judged training queries."""
    return pd.Series({q: ndcg_at_10([clip_ids[c] for c in top10[i]], qrels[q])
                      for i, q in enumerate(train_ids) if q in qrels}).reindex(scored)


def record(label, group, top_tr, top_te, ref=None, note=""):
    per = ndcg_rows(top_tr)
    per_query[label] = per
    pd.DataFrame([(q, " ".join(clip_ids[c] for c in top_te[i])) for i, q in enumerate(test_ids)],
                 columns=["query_id", "sound_ids"]).to_csv(OUT / f"submission_{label}.csv", index=False)
    row = dict(variant=label, group=group, train_ndcg=round(float(per.mean()), 4), compared_with=ref or "", note=note)
    if ref:
        d, lo, hi, p = paired_test(per_query[ref].to_numpy(), per.to_numpy())
        row.update(diff=round(float(d), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), p=round(float(p), 4))
    results.append(row)
    pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(per_query).to_csv(OUT / "per_query.csv", index_label="query_id")
    extra = f"  vs {ref} {row['diff']:+.4f}  p={row['p']}" if ref else ""
    print(f"[{(time.perf_counter() - T0) / 60:5.1f} min] {label:22s} {row['train_ndcg']:.4f}{extra}", flush=True)


def top10(m):
    return np.argsort(-m, axis=1)[:, :10]


# --- first stages: averages only ------------------------------------------------------------------------

S = {rw: stage1(rw) for rw in MODELS + SAMPLES}
FIRST = {"base": S[RW7]}
record("base", "first stage", top10(S[RW7][0]), top10(S[RW7][1]), note="the final method: greedy 7B rewrite")
if len(MODELS) > 1:
    FIRST["models_avg"] = mean_of([S[rw] for rw in MODELS])
    record("models_avg", "average", *map(top10, FIRST["models_avg"]), ref="base", note=f"{len(MODELS)} rewriter models")
if SAMPLES:
    FIRST["self_avg"] = mean_of([S[RW7]] + [S[rw] for rw in SAMPLES])
    record("self_avg", "average", *map(top10, FIRST["self_avg"]), ref="base", note=f"greedy + {len(SAMPLES)} sampled 7B rewrites")
if SAMPLES and len(MODELS) > 1:
    FIRST["all_avg"] = mean_of([S[rw] for rw in MODELS + SAMPLES])
    record("all_avg", "average", *map(top10, FIRST["all_avg"]), ref="models_avg",
           note=f"{len(MODELS)} models + {len(SAMPLES)} sampled 7B rewrites")

# --- audio LLM judge with a single weight ---------------------------------------------------------------


def zc(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-9)


def judge_matrix(ids, cand, judge):
    """Judge scores of the candidates; a missing one gets the mean of the query's known ones."""
    x = np.array([[judge.get(q, {}).get(clip_ids[c], np.nan) for c in cand[i]] for i, q in enumerate(ids)], dtype=float)
    known = ~np.isnan(x)
    mean = np.where(known.any(axis=1, keepdims=True),
                    np.where(known, x, 0.0).sum(axis=1, keepdims=True) / np.maximum(known.sum(axis=1, keepdims=True), 1), 0.0)
    return np.where(known, x, mean), float(known.mean())


def fuse(label, scores, judge, k):
    oof, test = scores
    ctr, cte = np.argsort(-oof, axis=1)[:, :k], np.argsort(-test, axis=1)[:, :k]
    jtr, cov_tr = judge_matrix(train_ids, ctr, judge)
    jte, cov_te = judge_matrix(test_ids, cte, judge)
    ftr, fte = zc(np.take_along_axis(oof, ctr, axis=1)), zc(np.take_along_axis(test, cte, axis=1))
    ztr, zte = zc(jtr), zc(jte)
    row_of = {q: i for i, q in enumerate(train_ids)}
    judged = np.array([row_of[q] for q in scored])

    def order(f, z, cand, lam):
        return np.take_along_axis(cand, np.argsort(-(f + lam * z), axis=1, kind="stable")[:, :10], axis=1)

    def mean_ndcg(lam, rows):
        t = order(ftr[rows], ztr[rows], ctr[rows], lam)
        return float(np.mean([ndcg_at_10([clip_ids[c] for c in t[j]], qrels[train_ids[i]]) for j, i in enumerate(rows)]))

    note = f"top {k}; judge known for {cov_tr:.0%} of train and {cov_te:.0%} of test candidates"
    record(f"judge1_{label}_k{k}", "judge, weight 1", order(ftr, ztr, ctr, 1.0), order(fte, zte, cte, 1.0), ref=label, note=note)
    top_tr, picks = np.zeros((len(train_ids), 10), dtype=int), []
    for tr, held in folds:
        rows = np.intersect1d(tr, judged)
        lam = max(GRID, key=lambda g: mean_ndcg(g, rows))
        picks.append(lam)
        top_tr[held] = order(ftr[held], ztr[held], ctr[held], lam)
    lam_all = max(GRID, key=lambda g: mean_ndcg(g, judged))
    record(f"judge_{label}_k{k}", "judge, one fitted weight", top_tr, order(fte, zte, cte, lam_all), ref=label,
           note=note + f"; weight per fold {picks}, for the test ranking {lam_all}")


if JUDGE and JUDGE.exists():
    judge = json.loads(JUDGE.read_text())
    done_tr, done_te = sum(q in judge for q in scored), sum(q in judge for q in test_ids)
    print(f"judge scores: {done_tr}/{len(scored)} training queries, {done_te}/{len(test_ids)} test queries", flush=True)
    if done_tr == len(scored):
        for label, scores in FIRST.items():
            for k in (20, 50):
                fuse(label, scores, judge, k)
    else:
        print("the judge has not finished the training queries: its variants are skipped", flush=True)
else:
    done_te = None
    print("no judge file: only the averages are compared", flush=True)

res = pd.DataFrame(results)
text = "\n".join([
    f"rewriter models: {len(MODELS)}; sampled 7B rewrites: {len(SAMPLES)}; judge file: {JUDGE if JUDGE and JUDGE.exists() else None}"
    + (f"; test queries judged: {done_te}/{len(test_ids)}" if done_te is not None else ""), "",
    "RESULTS (train, 5-fold out-of-fold nDCG@10; diff, 95% CI and paired p against 'compared_with')",
    res.drop(columns=["note"]).to_string(index=False), "",
    "Nothing here fits more than one number on the training queries.",
    "A test query the judge did not reach keeps its first-stage order.",
    f"total {(time.perf_counter() - T0) / 60:.1f} min"])
(OUT / "tables.txt").write_text(text)
print("\n" + text)
