"""Does the four-ranker average need four different LLMs, or only several rewrites of the post?

    uv run python exp3.py <output_folder>

The second Kaggle submission averages four rankers that differ only in which LLM rewrote the post
(Qwen2.5-7B and three larger models). Here the control: the 7B rewriter alone writes several
rewrites of each post by sampling (rw_samples.py), one ranker is trained per rewrite exactly as
in the final method (the 14 scores of configs/audio_final.yaml, same folds), and the rankers'
scores are averaged. No new model and no new score is involved.

    one rewrite        base (greedy 7B rewrite), each sampled 7B rewrite (t07_s1 = temperature 0.7,
                       sample 1), each larger model
    same model         t07_avg_n    = greedy 7B rewrite + (n - 1) rewrites sampled at temperature 0.7
                       t07_only     = the rewrites sampled at temperature 0.7 only
                       self_avg_all = greedy 7B rewrite + every sampled rewrite (if two temperatures)
    different models   models_avg_n = the first n of 7B, lab, dense, glimmer (n = 4 is the Kaggle average)
    both               all_avg      = the four models + every sampled rewrite

All numbers are 5-fold out-of-fold nDCG@10 on the 279 training queries, compared with a paired
test (src/significance.py). Every variant also writes its test ranking (submission_<variant>.csv).
"""
import itertools
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.eval import ndcg_at_10
from src.common.paths import CACHE, ROOT
from src.significance import paired_test
from src.task1 import data
from src.task1.learning import ltr
from src.task1.learning.features import FeatureBuilder

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7 = cfg["rewrite_tag"]
BASE = list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
AUDIO_TAGS = sorted({n.split("@")[1] for n in BASE if "@" in n})
BIG = {"Qwen4_Q8_v2": "lab", "Qwen38_Q8_v2": "dense", "MuseGlimmer15_30B_Q8_low_v2": "glimmer"}

clip_ids = data.load_corpus().sound_id.tolist()
clip_pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
all_ids = train_ids + test_ids
scored = [q for q in train_ids if q in qrels]


def rewrites_of(rw):
    p = CACHE / "text" / "rewrites" / f"{rw}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ready(rw):
    """Rewrites and text embeddings exist for every query."""
    table = rewrites_of(rw)
    if not table or not all(q in table for q in all_ids):
        return False
    for t in AUDIO_TAGS:
        for m in ("rewrite", "rewrite+title_query"):
            p = CACHE / "text" / f"{t}_{m}_{rw}.pkl"
            if not p.exists() or not all(q in pickle.loads(p.read_bytes()) for q in all_ids):
                return False
    return True


def short(tag):
    """Qwen2.5-7B-Instruct_v2t07s3 -> ("t07", 3)"""
    m = re.fullmatch(re.escape(RW7) + r"(t\d+)s(\d+)", tag)
    return (m.group(1), int(m.group(2))) if m else None


SETS = {}  # temperature code -> sampled rewrite tags, in sample order
for tag in sorted((p.stem for p in (CACHE / "text" / "rewrites").glob(f"{RW7}t*s*.json") if short(p.stem) and ready(p.stem)),
                  key=short):
    SETS.setdefault(short(tag)[0], []).append(tag)
SAMPLES = [t for tags in SETS.values() for t in tags]
MODELS = [RW7] + [rw for rw in BIG if ready(rw)]
print(f"sampled 7B rewrites: {SETS}\nrewriter models: {MODELS}", flush=True)
assert SAMPLES, "no sampled rewrites found: run rw_samples.py first"

# --- one ranker per rewrite, exactly as src/task1/pipeline.py -----------------------------------------


def stage1(rw):
    """Out-of-fold train scores and test scores of the final method's ranker with this rewrite."""
    b = FeatureBuilder(dict(cfg, rewrite_tag=rw))
    x = {s: np.stack([ltr.zscore_rows(v) for v in b.build(Q[s], BASE).values()], axis=-1) for s in ("train", "test")}
    oof = ltr.out_of_fold_scores(x["train"], train_ids, qrels, clip_pos, n_folds=L["folds"], seed=L["seed"], **FIT)
    full = ltr.fit(x["train"], train_ids, qrels, clip_pos, seed=L["seed"], **FIT)
    return oof, ltr.predict(full, x["test"])


results, per_query = [], {}


def ndcg_of(oof):
    return pd.Series({q: ndcg_at_10([clip_ids[c] for c in np.argsort(-oof[i])[:10]], qrels[q])
                      for i, q in enumerate(train_ids) if q in qrels}).reindex(scored)


def mean_of(parts):
    return np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0)


def run(label, group, scores, ref=None, note=""):
    oof, test = scores
    per = ndcg_of(oof)
    per_query[label] = per
    pd.DataFrame([(q, " ".join(clip_ids[c] for c in np.argsort(-test[i])[:10])) for i, q in enumerate(test_ids)],
                 columns=["query_id", "sound_ids"]).to_csv(OUT / f"submission_{label}.csv", index=False)
    row = dict(variant=label, group=group, train_ndcg=round(float(per.mean()), 4), compared_with=ref or "", note=note)
    if ref:
        d, lo, hi, p = paired_test(per_query[ref].to_numpy(), per.to_numpy())
        row.update(diff=round(float(d), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), p=round(float(p), 4))
    results.append(row)
    pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(per_query).to_csv(OUT / "per_query.csv", index_label="query_id")
    extra = f"  vs {ref} {row['diff']:+.4f}  p={row['p']}" if ref else ""
    print(f"[{(time.perf_counter() - T0) / 60:5.1f} min] {label:14s} {row['train_ndcg']:.4f}{extra}", flush=True)
    return scores


S = {}
S[RW7] = run("base", "one rewrite", stage1(RW7), note="the final method: greedy 7B rewrite")
for rw in SAMPLES:
    S[rw] = run("{}_s{}".format(*short(rw)), "one rewrite", stage1(rw), "base", "one sampled 7B rewrite")
for rw in MODELS[1:]:
    S[rw] = run(BIG[rw], "one rewrite", stage1(rw), "base", "rewrite by a larger model")

for t, tags in SETS.items():
    for n in range(2, len(tags) + 2):
        run(f"{t}_avg_{n}", "same model", mean_of([S[RW7]] + [S[rw] for rw in tags[:n - 1]]), "base",
            f"greedy + {n - 1} sampled 7B rewrites")
    if len(tags) > 1:
        run(f"{t}_only", "same model", mean_of([S[rw] for rw in tags]), "base", f"{len(tags)} sampled 7B rewrites only")
if len(SETS) > 1:
    run("self_avg_all", "same model", mean_of([S[RW7]] + [S[rw] for rw in SAMPLES]), "base",
        f"greedy + all {len(SAMPLES)} sampled 7B rewrites")
for n in range(2, len(MODELS) + 1):
    run(f"models_avg_{n}", "different models", mean_of([S[rw] for rw in MODELS[:n]]), "base",
        " + ".join(["7b"] + [BIG[rw] for rw in MODELS[1:n]]))
if len(MODELS) > 1:
    run("all_avg", "both", mean_of([S[rw] for rw in MODELS + SAMPLES]), f"models_avg_{len(MODELS)}",
        f"{len(MODELS)} models + {len(SAMPLES)} sampled 7B rewrites")

# --- same number of rankers: one model against several models -----------------------------------------

pairs = []


def pair(a, b):
    d, lo, hi, p = paired_test(per_query[b].to_numpy(), per_query[a].to_numpy())
    pairs.append(dict(same_model=a, different_models=b, same_minus_different=round(float(d), 4),
                      ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), p=round(float(p), 4)))


for t, tags in SETS.items():
    for n in range(2, min(len(MODELS), len(tags) + 1) + 1):
        pair(f"{t}_avg_{n}", f"models_avg_{n}")
    if len(MODELS) > 1 and len(tags) + 1 > len(MODELS):
        pair(f"{t}_avg_{len(tags) + 1}", f"models_avg_{len(MODELS)}")
if len(SETS) > 1 and len(MODELS) > 1:
    pair("self_avg_all", f"models_avg_{len(MODELS)}")

# --- how much does the choice of samples matter: every way of picking n - 1 of the samples -------------

subsets = []
for t, tags in SETS.items():
    for n in range(2, len(tags) + 2):
        vals = [float(ndcg_of(mean_of([S[RW7]] + [S[rw] for rw in combo])[0]).mean())
                for combo in itertools.combinations(tags, n - 1)]
        subsets.append(dict(temperature=t, rankers=n, choices=len(vals), mean=round(float(np.mean(vals)), 4),
                            lowest=round(min(vals), 4), highest=round(max(vals), 4)))

# --- how different are the sampled rewrites from the greedy one (training posts, numbers only) --------


def words(lines):
    return set(re.findall(r"[a-z0-9']+", " ".join(lines).lower()))


greedy = rewrites_of(RW7)
diversity = []
for rw in SAMPLES:
    table = rewrites_of(rw)
    same = np.mean([list(table[q]) == list(greedy[q]) for q in train_ids])
    jac = np.mean([len(words(table[q]) & words(greedy[q])) / max(len(words(table[q]) | words(greedy[q])), 1) for q in train_ids])
    diversity.append(dict(sample="{}_s{}".format(*short(rw)), identical_to_greedy=round(float(same), 3),
                          shared_word_share=round(float(jac), 3),
                          captions_per_post=round(float(np.mean([len(table[q]) for q in train_ids])), 2)))

res = pd.DataFrame(results)
text = "\n".join([
    "sampled 7B rewrites: " + ", ".join(f"{len(v)} at {t}" for t, v in SETS.items()) + f"; rewriter models: {len(MODELS)}", "",
    "RESULTS (train, 5-fold out-of-fold nDCG@10; diff, 95% CI and paired p against 'compared_with')",
    res.to_string(index=False), "",
    "ONE MODEL AGAINST SEVERAL MODELS: several rewrites by the 7B model against one rewrite by each model",
    pd.DataFrame(pairs).to_string(index=False) if pairs else "(the larger models' rewrites are not in the cache)", "",
    "CHOICE OF SAMPLES: greedy + (rankers - 1) sampled rewrites, over every choice of the samples",
    pd.DataFrame(subsets).to_string(index=False), "",
    "HOW DIFFERENT THE SAMPLED REWRITES ARE from the greedy rewrite (training posts)",
    pd.DataFrame(diversity).to_string(index=False), "",
    f"total {(time.perf_counter() - T0) / 60:.1f} min"])
(OUT / "tables.txt").write_text(text)
print("\n" + text)
