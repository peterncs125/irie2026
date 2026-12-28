"""Do the FineLAP scores (finelap_feats.py) help when they are added to the 14 scores?

    uv run python exp6.py <output_folder>

Only the first stage changes: a few scores are added to the logistic-regression ranker, nothing else
is learned. The first stage has so far scored the same on the training queries and on Kaggle.

    +frame      frame_mean, frame_min          short phrases against single 0.16 s frames (new kind of evidence)
    +frame3     + frame_rw                     the rewrite captions against single frames as well
    +global     global_phr, global_rw          FineLAP used like the other audio models (10 s windows)
    +all        all five
    avg_*       the same scores added to the ranker of every rewriter model, rankers averaged

5-fold out-of-fold nDCG@10 on the training queries, paired test against base / models_avg.
Every variant writes its test ranking (submission_<variant>.csv).
"""
import pickle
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
BIG = ["Qwen4_Q8_v2", "Qwen38_Q8_v2", "MuseGlimmer15_30B_Q8_low_v2"]
SETS = {"frame": ["frame_mean", "frame_min"], "frame3": ["frame_mean", "frame_min", "frame_rw"],
        "global": ["global_phr", "global_rw"], "all": ["frame_mean", "frame_min", "frame_rw", "global_phr", "global_rw"]}

clip_ids = data.load_corpus().sound_id.tolist()
clip_pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
all_ids = train_ids + test_ids
scored = [q for q in train_ids if q in qrels]

Z = np.load(CACHE / "finelap" / "feats.npz", allow_pickle=False)
assert [str(c) for c in clip_ids] == [str(c) for c in Z["clip_ids"]], "clips of feats.npz do not match the corpus"
assert [str(q) for q in train_ids] == list(Z["train_ids"]) and [str(q) for q in test_ids] == list(Z["test_ids"]), \
    "queries of feats.npz do not match"
FL = {n: {s: Z[f"{s}_{n}"].astype(float) for s in ("train", "test")} for n in SETS["all"]}


def ready(rw):
    for t in AUDIO_TAGS:
        f = CACHE / "text" / f"{t}_rewrite+title_query_{rw}.pkl"
        if not f.exists() or not all(q in pickle.loads(f.read_bytes()) for q in all_ids):
            return False
    return (CACHE / "text" / "rewrites" / f"{rw}.json").exists()


MODELS = [RW7] + [rw for rw in BIG if ready(rw)]
print(f"rewriter models: {len(MODELS)}; FineLAP scores: {list(FL)}", flush=True)
_base = {}


def base_feats(rw):
    if rw not in _base:
        b = FeatureBuilder(dict(cfg, rewrite_tag=rw))
        _base[rw] = {s: list(b.build(Q[s], BASE).values()) for s in ("train", "test")}
    return _base[rw]


def rank(rw, extra=()):
    feats = {s: base_feats(rw)[s] + [FL[n][s] for n in extra] for s in ("train", "test")}
    x = {s: np.stack([ltr.zscore_rows(m) for m in feats[s]], axis=-1) for s in feats}
    oof = ltr.out_of_fold_scores(x["train"], train_ids, qrels, clip_pos, n_folds=L["folds"], seed=L["seed"], **FIT)
    full = ltr.fit(x["train"], train_ids, qrels, clip_pos, seed=L["seed"], **FIT)
    return oof, ltr.predict(full, x["test"])


results, per_query = [], {}


def per_of(oof):
    return pd.Series({q: ndcg_at_10([clip_ids[c] for c in np.argsort(-oof[i])[:10]], qrels[q])
                      for i, q in enumerate(train_ids) if q in qrels}).reindex(scored)


def record(label, group, scores, ref=None):
    oof, test = scores
    per = per_of(oof)
    per_query[label] = per
    pd.DataFrame([(q, " ".join(clip_ids[c] for c in np.argsort(-test[i])[:10])) for i, q in enumerate(test_ids)],
                 columns=["query_id", "sound_ids"]).to_csv(OUT / f"submission_{label}.csv", index=False)
    row = dict(variant=label, group=group, train_ndcg=round(float(per.mean()), 4), compared_with=ref or "")
    if ref:
        d, lo, hi, p = paired_test(per_query[ref].to_numpy(), per.to_numpy())
        row.update(diff=round(float(d), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), p=round(float(p), 4))
    results.append(row)
    pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(per_query).to_csv(OUT / "per_query.csv", index_label="query_id")
    extra = f"  vs {ref} {row['diff']:+.4f}  p={row['p']}" if ref else ""
    print(f"[{(time.perf_counter() - T0) / 60:5.1f} min] {label:16s} {row['train_ndcg']:.4f}{extra}", flush=True)


def mean_of(parts):
    return np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0)


# each FineLAP score alone, without anything learned: is there signal at all?
alone = []
for n in FL:
    alone.append(dict(score=n, train_ndcg_alone=round(float(per_of(FL[n]["train"]).mean()), 4)))

single = {"base": rank(RW7)}
record("base", "one ranker (7B)", single["base"])
for name, extra in SETS.items():
    single[name] = rank(RW7, extra)
    record(f"+{name}", "one ranker (7B)", single[name], "base")
if len(MODELS) > 1:
    record("models_avg", "average of rewriter models", mean_of([single["base"]] + [rank(rw) for rw in MODELS[1:]]), "base")
    for name, extra in SETS.items():
        record(f"avg_+{name}", "average of rewriter models", mean_of([single[name]] + [rank(rw, extra) for rw in MODELS[1:]]), "models_avg")

text = "\n".join([
    f"rewriter models: {len(MODELS)}", "",
    "EACH FineLAP SCORE ALONE (no ranker, nothing learned; the other audio models reach about 0.15 to 0.25 this way)",
    pd.DataFrame(alone).to_string(index=False), "",
    "RESULTS (train, 5-fold out-of-fold nDCG@10; diff, 95% CI and paired p against 'compared_with')",
    pd.DataFrame(results).to_string(index=False), "",
    f"total {(time.perf_counter() - T0) / 60:.1f} min"])
(OUT / "tables.txt").write_text(text)
print("\n" + text)
