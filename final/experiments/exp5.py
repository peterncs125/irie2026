"""Do adapters trained on synthetic posts (synth_make.py) help the real queries?

    uv run python exp5.py <output_folder>

The final method learns one adapter W per audio model from the 279 labelled posts. Here W is learned
from the synthetic posts instead, each paired with the clip it was written for, by the same closed
form (ridge towards the identity). Such a W never sees a real label, so applying it to the 279 real
training queries needs no cross-validation, and their score is an honest check of W.

    syn_add_l<lam>      the 14 scores + 3 scores from the synthetic adapters (17 scores)
    syn_replace_l<lam>  the 3 adapter scores replaced by the synthetic ones (14 scores)
    both_replace        adapters learned from synthetic + real posts together (real ones out-of-fold)
    avg_*               the same with one ranker per rewriter model, averaged (as the Kaggle average);
                        the same W (learned with 7B rewrites) is applied to every rewriter's query vectors

5-fold out-of-fold nDCG@10 on the training queries, paired test against base / models_avg.
Every variant writes its test ranking (submission_<variant>.csv).
"""
import json
import pickle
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
from src.task1.experts.rank import embed_queries
from src.task1.learning import adapter, ltr
from src.task1.learning.features import FeatureBuilder

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7 = cfg["rewrite_tag"]
BASE = list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
LAM0 = cfg.get("adapter", {}).get("lam", 10.0)
LAMS = [LAM0, 10 * LAM0]
AUDIO_TAGS = sorted({n.split("@")[1] for n in BASE if "@" in n})
BIG = ["Qwen4_Q8_v2", "Qwen38_Q8_v2", "MuseGlimmer15_30B_Q8_low_v2"]

clip_ids = data.load_corpus().sound_id.tolist()
clip_pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
all_ids = train_ids + test_ids
scored = [q for q in train_ids if q in qrels]


def ready(rw):
    for t in AUDIO_TAGS:
        f = CACHE / "text" / f"{t}_rewrite+title_query_{rw}.pkl"
        if not f.exists() or not all(q in pickle.loads(f.read_bytes()) for q in all_ids):
            return False
    return (CACHE / "text" / "rewrites" / f"{rw}.json").exists()


MODELS = [RW7] + [rw for rw in BIG if ready(rw)]
posts = json.loads((CACHE / "synth" / "posts.json").read_text())
builders = {rw: FeatureBuilder(dict(cfg, rewrite_tag=rw)) for rw in MODELS}
index = {t: builders[RW7]._index(t) for t in AUDIO_TAGS}
for b in builders.values():
    b._indices = index  # one copy of the window vectors for every rewriter

# --- adapters from the synthetic posts ---------------------------------------------------------------------

SYN = {}
for t in AUDIO_TAGS:
    z = np.load(CACHE / "synth" / f"qvec_{t}.npz", allow_pickle=False)
    ids, qs = [str(i) for i in z["ids"]], z["vectors"].astype(float)
    ts = adapter.targets(qs, ids, {i: {posts[i]["sound_id"]: 1} for i in ids}, index[t])
    SYN[t] = (qs, ts)
print(f"synthetic posts: {len(ids)}; rewriter models: {len(MODELS)}; lambdas: {LAMS}", flush=True)
W_SYN = {(t, lam): adapter.fit(*SYN[t], lam) for t in AUDIO_TAGS for lam in LAMS}


def clip_scores(v, t):
    sims = v @ index[t].matrix.T
    return np.maximum.reduceat(sims, index[t].starts, axis=1)


def real_vectors(rw, t):
    return {s: adapter.query_vectors(embed_queries(Q[s], "rewrite+title_query", t, rw), Q[s].query_id.tolist()).astype(float)
            for s in ("train", "test")}


def syn_feature(rw, t, lam):
    v = real_vectors(rw, t)
    return {s: clip_scores(adapter.adapt(v[s], W_SYN[(t, lam)]), t) for s in ("train", "test")}


def both_feature(rw, t):
    """Adapter from synthetic + real posts; the real training queries are adapted out-of-fold."""
    v = real_vectors(rw, t)
    qs, ts = SYN[t]
    tr_t = adapter.targets(v["train"], train_ids, qrels, index[t])
    out = np.zeros_like(v["train"])
    for tr, held in KFold(5, shuffle=True, random_state=0).split(v["train"]):
        w = adapter.fit(np.vstack([qs, v["train"][tr]]), np.vstack([ts, tr_t[tr]]), LAM0)
        out[held] = adapter.adapt(v["train"][held], w)
    w = adapter.fit(np.vstack([qs, v["train"]]), np.vstack([ts, tr_t]), LAM0)
    return {"train": clip_scores(out, t), "test": clip_scores(adapter.adapt(v["test"], w), t)}


# --- rankers ---------------------------------------------------------------------------------------------

_base = {}


def base_feats(rw):
    if rw not in _base:
        _base[rw] = {s: builders[rw].build(Q[s], BASE) for s in ("train", "test")}
    return _base[rw]


def rank(feats):
    """feats: {split: [(n_queries, n_clips) arrays]} -> out-of-fold train scores and test scores."""
    x = {s: np.stack([ltr.zscore_rows(m) for m in feats[s]], axis=-1) for s in ("train", "test")}
    oof = ltr.out_of_fold_scores(x["train"], train_ids, qrels, clip_pos, n_folds=L["folds"], seed=L["seed"], **FIT)
    full = ltr.fit(x["train"], train_ids, qrels, clip_pos, seed=L["seed"], **FIT)
    return oof, ltr.predict(full, x["test"])


def variant(rw, kind, lam=None):
    b = base_feats(rw)
    if kind == "base":
        return rank({s: list(b[s].values()) for s in b})
    new = {t: (both_feature(rw, t) if kind == "both_replace" else syn_feature(rw, t, lam)) for t in AUDIO_TAGS}
    if kind == "syn_add":
        return rank({s: list(b[s].values()) + [new[t][s] for t in AUDIO_TAGS] for s in b})
    return rank({s: [new[n.split("@")[1]][s] if n.startswith("adapter@") else m for n, m in b[s].items()] for s in b})


results, per_query = [], {}


def record(label, group, scores, ref=None, note=""):
    oof, test = scores
    per = pd.Series({q: ndcg_at_10([clip_ids[c] for c in np.argsort(-oof[i])[:10]], qrels[q])
                     for i, q in enumerate(train_ids) if q in qrels}).reindex(scored)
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
    print(f"[{(time.perf_counter() - T0) / 60:5.1f} min] {label:22s} {row['train_ndcg']:.4f}{extra}", flush=True)


KINDS = [("syn_add", lam) for lam in LAMS] + [("syn_replace", lam) for lam in LAMS] + [("both_replace", None)]


def name(kind, lam):
    return kind if lam is None else f"{kind}_l{lam:g}"


def mean_of(parts):
    return np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0)


single = {("base", None): variant(RW7, "base")}
record("base", "one ranker (7B)", single[("base", None)], note="the final method")
for kind, lam in KINDS:
    single[(kind, lam)] = variant(RW7, kind, lam)
    record(name(kind, lam), "one ranker (7B)", single[(kind, lam)], "base")
if len(MODELS) > 1:
    record("models_avg", "average of rewriter models", mean_of([single[("base", None)]] + [variant(rw, "base") for rw in MODELS[1:]]), "base")
    for kind, lam in KINDS:
        record("avg_" + name(kind, lam), "average of rewriter models",
               mean_of([single[(kind, lam)]] + [variant(rw, kind, lam) for rw in MODELS[1:]]), "models_avg")

# how far the synthetic adapters move a query vector, and whether synthetic posts find their own clip
check = []
for t in AUDIO_TAGS:
    qs, ts = SYN[t]
    own = np.array([clip_pos[posts[i]["sound_id"]] for i in ids])
    hit = float(np.mean(np.argmax(clip_scores(qs[:500], t), axis=1) == own[:500]))
    row = dict(audio_model=t, synthetic_posts=len(ids), own_clip_ranked_first_before_adapter=round(hit, 3))
    for lam in LAMS:
        row[f"change_of_W_from_identity_l{lam:g}"] = round(float(np.linalg.norm(W_SYN[(t, lam)] - np.eye(qs.shape[1])) / np.sqrt(qs.shape[1])), 3)
    check.append(row)

text = "\n".join([
    f"synthetic posts: {len(ids)}; rewriter models: {len(MODELS)}", "",
    "RESULTS (train, 5-fold out-of-fold nDCG@10; diff, 95% CI and paired p against 'compared_with')",
    pd.DataFrame(results).drop(columns=["note"]).to_string(index=False), "",
    "CHECKS on the synthetic posts (first 500): how often a post ranks its own clip first with the plain text vector",
    pd.DataFrame(check).to_string(index=False), "",
    f"total {(time.perf_counter() - T0) / 60:.1f} min"])
(OUT / "tables.txt").write_text(text)
print("\n" + text)
