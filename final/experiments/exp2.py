"""Overnight comparison for Task 1: new scores, averaging over rewriters, and a second ranking stage.

    uv run python exp2.py <output_folder> [xenc.json]

All variants are scored on the 279 training queries with 5-fold out-of-fold predictions, as the
final method is (src/task1/pipeline.py), and compared with a paired test (src/significance.py).

  single ranker (7B rewrites), compared with "base" (the 14 scores of configs/audio_final.yaml):
      oea_*     scores of the OEA audio-text model(s) embedded by oea_embed.py
      bm25      word matching (BM25) of the post and of the rewrite against the clip captions
      prf       feedback in audio space: each audio model re-scores clips by their similarity to its
                own top 5 clips (the ranker decides how much weight this gets)
  average of one ranker per rewriter (as the second Kaggle submission), compared with "avg_base"
  second stage, compared with its first stage "avg_oea" (or "avg_base" if OEA is missing):
      a ranker trained only on the first stage's top 50 clips of each query (logistic regression or
      gradient-boosted trees), optionally with a yes/no relevance score from an audio LLM (xenc.json)

Every variant also writes its test ranking (submission_<variant>.csv). The first stage's scores
and top 50 lists are saved for the audio LLM step (cands.json).
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from src.common.eval import ndcg_at_10
from src.common.paths import CACHE, ROOT
from src.significance import paired_test
from src.task1 import data
from src.task1.learning import ltr
from src.task1.learning.features import FeatureBuilder
from src.task1.query.text import clean

OUT = Path(sys.argv[1])
XENC = Path(sys.argv[2]) if len(sys.argv) > 2 else None
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7 = cfg["rewrite_tag"]
BASE = list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
L["seed"] = int(__import__("os").environ.get("EXP2_SEED", L["seed"]))  # another split of the training queries
FIT = dict(C=L["C"], n_neg=L["n_neg"])
AUDIO_TAGS = sorted({n.split("@")[1] for n in BASE if "@" in n})
CAP_TAGS = sorted({n.split(":")[1] for n in BASE if ":" in n})
TOP_K = 50

corpus = data.load_corpus()
clip_ids = corpus.sound_id.tolist()
clip_pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
all_ids = train_ids + test_ids
scored = [q for q in train_ids if q in qrels]
folds = list(KFold(L["folds"], shuffle=True, random_state=L["seed"]).split(train_ids))


def pkl(name):
    p = CACHE / "text" / f"{name}.pkl"
    return pickle.loads(p.read_bytes()) if p.exists() else None


def covers(name, ids):
    d = pkl(name)
    return d is not None and all(i in d for i in ids)


def audio_ready(tag, rws):
    d = CACHE / "audio" / tag
    return (d.is_dir() and all((d / f"{s}.npy").exists() for s in clip_ids) and covers(f"{tag}_title_query", all_ids)
            and all(covers(f"{tag}_{m}_{rw}", all_ids) for rw in rws for m in ("rewrite", "rewrite+title_query")))


def rewrites_of(rw):
    p = CACHE / "text" / "rewrites" / f"{rw}.json"
    return json.loads(p.read_text()) if p.exists() else None


# rewriters whose rewrites and text embeddings exist for every query
RWS = [RW7]
for rw in ("Qwen4_Q8_v2", "Qwen38_Q8_v2", "MuseGlimmer15_30B_Q8_low_v2"):
    table = rewrites_of(rw)
    if table and all(q in table for q in all_ids) and all(
            covers(f"{t}_{m}_{rw}", all_ids) for t in AUDIO_TAGS for m in ("rewrite", "rewrite+title_query")):
        RWS.append(rw)
OEA_TAGS = [t for t in ("oea_qwen7b_cl_w30", "oea_qwen7b_ac_w30") if audio_ready(t, RWS)]
print(f"rewriters: {RWS}\nOEA models: {OEA_TAGS}\nxenc file: {XENC if XENC and XENC.exists() else None}", flush=True)

builders, _raw, _rewrites = {}, {}, {}


def builder(rw):
    if rw not in builders:
        builders[rw] = FeatureBuilder(dict(cfg, rewrite_tag=rw))
    return builders[rw]


def rewrite_text(rw, qid):
    if rw not in _rewrites:
        _rewrites[rw] = rewrites_of(rw)
    v = _rewrites[rw][qid]
    v = v.get("captions") if isinstance(v, dict) else v
    return " ".join([v] if isinstance(v, str) else list(v or []))


# --- BM25 over the captions of both captioners ---------------------------------------------------

def _bm25():
    docs = []
    for s in clip_ids:
        parts = []
        for cap in CAP_TAGS:
            p = CACHE / "audio" / f"captions_{cap}" / f"{s}.json"
            parts += [c for _, c in json.loads(p.read_text())["segments"]] if p.exists() else []
        docs.append(" ".join(parts))
    cv = CountVectorizer(lowercase=True)
    tf = cv.fit_transform(docs).astype(np.float64).tocsr()
    n, k1, b = tf.shape[0], 1.2, 0.75
    dl = np.asarray(tf.sum(axis=1)).ravel()
    df = np.asarray((tf > 0).sum(axis=0)).ravel()
    idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
    rows = np.repeat(np.arange(n), np.diff(tf.indptr))
    w = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * dl[rows] / max(dl.mean(), 1e-9)))
    return cv, sparse.csr_matrix((w, tf.indices, tf.indptr), shape=tf.shape)


_bm = {}


def bm25_scores(texts):
    if not _bm:
        _bm["cv"], _bm["w"] = _bm25()
    q = (_bm["cv"].transform(texts) > 0).astype(np.float64)
    return np.asarray((q @ _bm["w"].T).todense())


# --- feedback in audio space ---------------------------------------------------------------------

def prf(split, tag, rw, k=5):
    fb, queries = builder(rw), Q[split]
    first = raw(split, f"audio_rewrite_post@{tag}", rw)
    embs, index = fb._query_embs(queries, "rewrite+title_query", tag), fb._index(tag)
    out = np.empty_like(first, dtype=np.float64)
    for i, qid in enumerate(queries.query_id):
        qv = embs[qid].mean(axis=0)
        qv = qv / np.linalg.norm(qv)
        top = np.argsort(-first[i])[:k]
        z = first[i, top]
        wts = np.exp((z - z.max()) / max(z.std(), 1e-6))
        centre = np.zeros(index.matrix.shape[1])
        for c, wt in zip(top, wts / wts.sum()):
            win = index.matrix[index.starts[c]:index.starts[c] + index.counts[c]]
            centre += wt * win[np.argmax(win @ qv)]  # the part of the clip that matched the query
        out[i] = index.clip_scores((centre / np.linalg.norm(centre))[None])
    return out


def raw(split, name, rw):
    """(n_queries, n_clips) scores of one feature for one rewriter, before the per-query z-score."""
    key = (split, name, rw)
    if key not in _raw:
        queries = Q[split]
        if name == "bm25_post":
            _raw[key] = bm25_scores([clean(f"{r.title}. {r.query}") for r in queries.itertuples()])
        elif name == "bm25_rewrite":
            _raw[key] = bm25_scores([rewrite_text(rw, q) for q in queries.query_id])
        elif name.startswith("prf@"):
            _raw[key] = prf(split, name.split("@")[1], rw)
        else:
            _raw[key] = builder(rw).build(queries, [name])[name]
    return _raw[key]


def design(split, names, rw):
    return np.stack([ltr.zscore_rows(raw(split, n, rw)) for n in names], axis=-1)


def stage1(names, rw):
    """Out-of-fold train scores and test scores of one logistic-regression ranker."""
    x = design("train", names, rw)
    oof = ltr.out_of_fold_scores(x, train_ids, qrels, clip_pos, n_folds=L["folds"], seed=L["seed"], **FIT)
    full = ltr.fit(x, train_ids, qrels, clip_pos, seed=L["seed"], **FIT)
    return oof, ltr.predict(full, design("test", names, rw))


def averaged(names):
    parts = [stage1(names, rw) for rw in RWS]
    return np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0)


# --- bookkeeping ---------------------------------------------------------------------------------

results, per_query = [], {}


def ndcg_rows(top10_of):
    return pd.Series({q: ndcg_at_10(top10_of(i), qrels[q]) for i, q in enumerate(train_ids) if q in qrels}).reindex(scored)


def record(label, group, train_top10, test_top10, ref=None, note=""):
    per = ndcg_rows(train_top10)
    per_query[label] = per
    pd.DataFrame([(q, " ".join(test_top10(i))) for i, q in enumerate(test_ids)],
                 columns=["query_id", "sound_ids"]).to_csv(OUT / f"submission_{label}.csv", index=False)
    row = dict(variant=label, group=group, train_ndcg=round(float(per.mean()), 4), compared_with=ref or "", note=note)
    if ref:
        d, lo, hi, p = paired_test(per_query[ref].to_numpy(), per.to_numpy())
        row.update(diff=round(float(d), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), p=round(float(p), 4))
    results.append(row)
    pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(per_query).to_csv(OUT / "per_query.csv", index_label="query_id")
    extra = f"  vs {ref} {row['diff']:+.4f}  p={row['p']}" if ref else ""
    print(f"[{(time.perf_counter() - T0) / 60:5.1f} min] {label:24s} {row['train_ndcg']:.4f}{extra}", flush=True)


def from_scores(oof, test):
    return (lambda i: [clip_ids[c] for c in np.argsort(-oof[i])[:10]],
            lambda i: [clip_ids[c] for c in np.argsort(-test[i])[:10]])


def run(label, group, scores, ref=None, note=""):
    record(label, group, *from_scores(*scores), ref=ref, note=note)
    return scores


# --- 1. single ranker ------------------------------------------------------------------------------

def oea_feats(tags):
    return [f"{b}@{t}" for t in tags for b in ("audio_post", "audio_rewrite", "audio_rewrite_post", "adapter")]


BM = ["bm25_post", "bm25_rewrite"]
run("base", "single", stage1(BASE, RW7))
for t in OEA_TAGS:
    run(f"oea_{t.split('_')[2]}", "single", stage1(BASE + oea_feats([t]), RW7), "base")
if len(OEA_TAGS) > 1:
    run("oea_all", "single", stage1(BASE + oea_feats(OEA_TAGS), RW7), "base")
run("bm25", "single", stage1(BASE + BM, RW7), "base")
run("prf", "single", stage1(BASE + [f"prf@{t}" for t in AUDIO_TAGS], RW7), "base")
if OEA_TAGS:
    run("oea_all_bm25", "single", stage1(BASE + oea_feats(OEA_TAGS) + BM, RW7), "base")

# --- 2. average of one ranker per rewriter -----------------------------------------------------------

note = f"{len(RWS)} rewriters"
run("avg_base", "average", averaged(BASE), "base", note)
first_label, first_names = "avg_base", BASE
if OEA_TAGS:
    cl = OEA_TAGS[:1]
    S1 = run("avg_oea", "average", averaged(BASE + oea_feats(cl)), "avg_base", note)
    first_label, first_names = "avg_oea", BASE + oea_feats(cl)
    if len(OEA_TAGS) > 1:
        run("avg_oea_all", "average", averaged(BASE + oea_feats(OEA_TAGS)), "avg_base", note)
    run("avg_oea_all_bm25", "average", averaged(BASE + oea_feats(OEA_TAGS) + BM), "avg_base", note)
else:
    S1 = averaged(BASE)
run("avg_bm25", "average", averaged(BASE + BM), "avg_base", note)
s1_oof, s1_test = S1

# where the first stage loses its points, and what a perfect re-ranker of its top K could reach
order_tr = np.argsort(-s1_oof, axis=1)
diag = []
for k in (10, 20, 50, 100, 200):
    ceil, inside, total = [], 0, 0
    for i, q in enumerate(train_ids):
        if q not in qrels:
            continue
        rels = qrels[q]
        top = [clip_ids[c] for c in order_tr[i, :k]]
        ceil.append(ndcg_at_10(sorted(top, key=lambda s: -rels.get(s, 0))[:10], rels))
        inside += sum(1 for s in top if rels.get(s, 0) > 0)
        total += sum(1 for v in rels.values() if v > 0)
    diag.append(dict(first_stage=first_label, reorder_top=k, ceiling_ndcg=round(float(np.mean(ceil)), 4),
                     share_of_relevant_inside=round(inside / max(total, 1), 3)))
pd.DataFrame(diag).to_csv(OUT / "ceiling.csv", index=False)

cand_tr, cand_te = order_tr[:, :TOP_K], np.argsort(-s1_test, axis=1)[:, :TOP_K]
np.savez_compressed(OUT / "stage1_scores.npz", oof=s1_oof.astype(np.float32), test=s1_test.astype(np.float32))
(OUT / "cands.json").write_text(json.dumps({
    **{q: [clip_ids[c] for c in cand_tr[i]] for i, q in enumerate(train_ids)},
    **{q: [clip_ids[c] for c in cand_te[i]] for i, q in enumerate(test_ids)}}))

# --- 3. second stage on the top 50 of the first stage ------------------------------------------------

S2_NAMES = first_names + oea_feats(OEA_TAGS[1:]) + BM


def zcand(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-9)


def cand_features(split, s1, cand, xenc=None, only_first=False):
    """(n_queries, TOP_K, n_features): every feature standardised among the query's 50 candidates."""
    take = lambda m: np.take_along_axis(m, cand, axis=1)
    cols = [zcand(take(s1))]
    if not only_first:
        cols += [zcand(take(raw(split, n, RW7))) for n in S2_NAMES]
    if xenc is not None:
        ids = train_ids if split == "train" else test_ids
        x = np.full(cand.shape, np.nan)
        for i, q in enumerate(ids):
            got = xenc.get(q, {})
            x[i] = [got.get(clip_ids[c], np.nan) for c in cand[i]]
        fill = np.where(np.isnan(x).all(axis=1, keepdims=True), 0.0, np.nanmean(np.where(np.isnan(x), np.nan, x), axis=1, keepdims=True))
        cols.append(zcand(np.where(np.isnan(x), fill, x)))
    return np.stack(cols, axis=-1)


def labels_of(cand):
    y = np.zeros(cand.shape, dtype=int)
    w = np.ones(cand.shape)
    for i, q in enumerate(train_ids):
        rels = qrels.get(q, {})
        for j, c in enumerate(cand[i]):
            r = rels.get(clip_ids[c], 0)
            y[i, j], w[i, j] = int(r > 0), float(max(r, 1))
    return y, w


def make_model(kind):
    if kind == "lr":
        return LogisticRegression(C=1.0, max_iter=2000)
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0,
                                          min_samples_leaf=20, random_state=0)


def second_stage(label, kind, xenc=None, only_first=False, note=""):
    xtr, xte = cand_features("train", s1_oof, cand_tr, xenc, only_first), cand_features("test", s1_test, cand_te, xenc, only_first)
    y, w = labels_of(cand_tr)
    nf = xtr.shape[-1]
    s2 = np.zeros(cand_tr.shape)

    def fit(idx):
        return make_model(kind).fit(xtr[idx].reshape(-1, nf), y[idx].ravel(), sample_weight=w[idx].ravel())

    def score(m, x):
        f = m.decision_function(x.reshape(-1, nf)) if hasattr(m, "decision_function") else m.predict_proba(x.reshape(-1, nf))[:, 1]
        return f.reshape(x.shape[:2])

    for tr, held in folds:
        s2[held] = score(fit(tr), xtr[held])
    s2_test = score(fit(np.arange(len(train_ids))), xte)
    record(label, "second stage",
           lambda i: [clip_ids[c] for c in cand_tr[i][np.argsort(-s2[i], kind="stable")[:10]]],
           lambda i: [clip_ids[c] for c in cand_te[i][np.argsort(-s2_test[i], kind="stable")[:10]]],
           ref=first_label, note=note or f"top {TOP_K} of {first_label}, {nf} features")


second_stage("s2_check", "lr", only_first=True, note="first-stage score only: must equal the first stage")
second_stage("s2_lr", "lr")
second_stage("s2_gbdt", "gbdt")
if XENC and XENC.exists():
    xenc = json.loads(XENC.read_text())
    have = sum(1 for q in all_ids if q in xenc)
    print(f"xenc scores for {have}/{len(all_ids)} queries", flush=True)
    if have == len(all_ids):
        second_stage("s2_xenc_only", "lr", xenc, only_first=True, note="first-stage score + audio LLM score")
        second_stage("s2_lr_xenc", "lr", xenc)
        second_stage("s2_gbdt_xenc", "gbdt", xenc)
    else:
        print("xenc is incomplete: its variants are skipped", flush=True)

# --- 4. more second-stage variants ---------------------------------------------------------------------
SHARED = ("caption_post", "log_duration", "audio_post@", "bm25_post")  # scores that do not depend on the rewriter


def stage2_on(label, ref, oof, test, names, k=TOP_K, rws=(RW7,), note=""):
    """A second logistic-regression ranker on the top k clips of any first stage (its scores: oof, test)."""
    ctr, cte = np.argsort(-oof, axis=1)[:, :k], np.argsort(-test, axis=1)[:, :k]
    pairs = [(n, rw) for i, rw in enumerate(rws) for n in names if i == 0 or not n.startswith(SHARED)]

    def feats(split, s1, cand):
        take = lambda m: np.take_along_axis(m, cand, axis=1)
        return np.stack([zcand(take(s1))] + [zcand(take(raw(split, n, rw))) for n, rw in pairs], axis=-1)

    xtr, xte = feats("train", oof, ctr), feats("test", test, cte)
    y, w = labels_of(ctr)
    nf = xtr.shape[-1]
    s2 = np.zeros(ctr.shape)
    fit = lambda idx: make_model("lr").fit(xtr[idx].reshape(-1, nf), y[idx].ravel(), sample_weight=w[idx].ravel())
    sc = lambda m, x: m.decision_function(x.reshape(-1, nf)).reshape(x.shape[:2])
    for tr, held in folds:
        s2[held] = sc(fit(tr), xtr[held])
    s2t = sc(fit(np.arange(len(train_ids))), xte)
    record(label, "second stage",
           lambda i: [clip_ids[c] for c in ctr[i][np.argsort(-s2[i], kind="stable")[:10]]],
           lambda i: [clip_ids[c] for c in cte[i][np.argsort(-s2t[i], kind="stable")[:10]]],
           ref=ref, note=note or f"top {k} of {ref}, {nf} features")


b_oof, b_test = stage1(BASE, RW7)
stage2_on("s2single_lr", "base", b_oof, b_test, BASE, note="second stage on the original Task 1 system (7B only, 14 scores)")
if OEA_TAGS:
    o_names = BASE + oea_feats(OEA_TAGS[:1])
    o_oof, o_test = stage1(o_names, RW7)
    stage2_on("s2single_oea_lr", f"oea_{OEA_TAGS[0].split('_')[2]}", o_oof, o_test, o_names)
stage2_on("s2_lr_k20", first_label, s1_oof, s1_test, S2_NAMES, k=20)
stage2_on("s2_lr_k100", first_label, s1_oof, s1_test, S2_NAMES, k=100)
if len(RWS) > 1:
    stage2_on("s2_lr_4rw", first_label, s1_oof, s1_test, S2_NAMES, rws=tuple(RWS))

# --- 5. second stage with no new expert: only the original 14 scores of Task 1 --------------------------

def stage2_pure(label, ref, oof, test, rws=(RW7,), xenc=None, k=TOP_K, note=""):
    """Second logistic-regression ranker on the top k of a first stage, fed with the first-stage score and
    the 14 original scores (of one or of every rewriter); optionally the audio LLM score."""
    ctr, cte = np.argsort(-oof, axis=1)[:, :k], np.argsort(-test, axis=1)[:, :k]
    pairs = [(n, rw) for i, rw in enumerate(rws) for n in BASE if i == 0 or not n.startswith(("caption_post", "log_duration"))]

    def feats(split, s1, cand):
        take = lambda m: np.take_along_axis(m, cand, axis=1)
        cols = [zcand(take(s1))] + [zcand(take(raw(split, n, rw))) for n, rw in pairs]
        if xenc is not None:
            ids = train_ids if split == "train" else test_ids
            x = np.array([[xenc.get(q, {}).get(clip_ids[c], np.nan) for c in cand[i]] for i, q in enumerate(ids)], dtype=float)
            known = ~np.isnan(x)
            mean = np.where(known.any(axis=1, keepdims=True), np.where(known, x, 0.0).sum(axis=1, keepdims=True)
                            / np.maximum(known.sum(axis=1, keepdims=True), 1), 0.0)
            cols.append(zcand(np.where(known, x, mean)))
        return np.stack(cols, axis=-1)

    xtr, xte = feats("train", oof, ctr), feats("test", test, cte)
    y, w = labels_of(ctr)
    nf = xtr.shape[-1]
    s2 = np.zeros(ctr.shape)
    fit = lambda idx: make_model("lr").fit(xtr[idx].reshape(-1, nf), y[idx].ravel(), sample_weight=w[idx].ravel())
    sc = lambda m, x: m.decision_function(x.reshape(-1, nf)).reshape(x.shape[:2])
    for tr, held in folds:
        s2[held] = sc(fit(tr), xtr[held])
    s2t = sc(fit(np.arange(len(train_ids))), xte)
    record(label, "no new expert",
           lambda i: [clip_ids[c] for c in ctr[i][np.argsort(-s2[i], kind="stable")[:10]]],
           lambda i: [clip_ids[c] for c in cte[i][np.argsort(-s2t[i], kind="stable")[:10]]],
           ref=ref, note=note or f"top {k} of {ref}, {nf} features")


p_oof, p_test = stage1(BASE, RW7)
stage2_pure("pure_single_s2", "base", p_oof, p_test, note="original Task 1 (7B, 14 scores) + second stage")
a_oof, a_test = averaged(BASE)
stage2_pure("pure_avg_s2", "avg_base", a_oof, a_test, note="four-ranker average of the original 14 scores + second stage")
if len(RWS) > 1:
    stage2_pure("pure_avg_s2_4rw", "avg_base", a_oof, a_test, rws=tuple(RWS),
                note="same; the second stage sees the 14 scores of every rewriter")
if XENC and XENC.exists():
    _x = json.loads(XENC.read_text())
    if all(q in _x for q in all_ids):
        stage2_pure("pure_avg_s2_xenc", "avg_base", a_oof, a_test, xenc=_x,
                    note="four-ranker average + second stage + audio LLM score (candidates of avg_oea; gaps filled)")

# --- 6. the first stage stays the original one; only the second stage sees the new scores ----------------

def stage2_mix(label, ref, oof, test, names, k=TOP_K, note=""):
    """Second logistic-regression ranker on the top k of an unchanged first stage. Its inputs are the
    first-stage score and the scores in `names` (7B rewrite), standardised among the candidates."""
    ctr, cte = np.argsort(-oof, axis=1)[:, :k], np.argsort(-test, axis=1)[:, :k]

    def feats(split, s1, cand):
        take = lambda m: np.take_along_axis(m, cand, axis=1)
        return np.stack([zcand(take(s1))] + [zcand(take(raw(split, n, RW7))) for n in names], axis=-1)

    xtr, xte = feats("train", oof, ctr), feats("test", test, cte)
    y, w = labels_of(ctr)
    nf = xtr.shape[-1]
    s2 = np.zeros(ctr.shape)
    fit = lambda idx: make_model("lr").fit(xtr[idx].reshape(-1, nf), y[idx].ravel(), sample_weight=w[idx].ravel())
    sc = lambda m, x: m.decision_function(x.reshape(-1, nf)).reshape(x.shape[:2])
    for tr, held in folds:
        s2[held] = sc(fit(tr), xtr[held])
    s2t = sc(fit(np.arange(len(train_ids))), xte)
    record(label, "old first stage",
           lambda i: [clip_ids[c] for c in ctr[i][np.argsort(-s2[i], kind="stable")[:10]]],
           lambda i: [clip_ids[c] for c in cte[i][np.argsort(-s2t[i], kind="stable")[:10]]],
           ref=ref, note=note or f"top {k} of {ref}, {nf} features")


m_single, m_avg = stage1(BASE, RW7), averaged(BASE)
m_sets = [("bm25", BM)]
if OEA_TAGS:
    m_oea = oea_feats(OEA_TAGS[:1])
    m_sets = [("oea", m_oea), ("oea_bm25", m_oea + BM), ("bm25", BM)]
for m_name, m_extra in m_sets:
    stage2_mix(f"t1_s2_{m_name}", "base", *m_single, BASE + m_extra,
               note=f"original Task 1 first, then a second stage that sees the 14 scores + {m_name}")
    stage2_mix(f"avg_s2_{m_name}", "avg_base", *m_avg, BASE + m_extra,
               note=f"four-ranker average first, then a second stage that sees the 14 scores + {m_name}")

# --- 7. candidates for the audio LLM: every clip in the top 50 of any of the first stages ---------------
u_parts = [m_single, m_avg, (s1_oof, s1_test)]
u_cands = {}
for u_col, u_ids in ((0, train_ids), (1, test_ids)):
    for i, q in enumerate(u_ids):
        u_cands[q] = [clip_ids[c] for c in sorted({int(c) for p in u_parts for c in np.argsort(-p[u_col][i])[:TOP_K]})]
(OUT / "cands_union.json").write_text(json.dumps(u_cands))
print(f"cands_union.json: {np.mean([len(v) for v in u_cands.values()]):.1f} clips per query on average", flush=True)

res = pd.DataFrame(results)
text = "\n".join([
    f"rewriters: {len(RWS)}; OEA models: {OEA_TAGS}; first stage for the second stage: {first_label}", "",
    "RESULTS (train, 5-fold out-of-fold nDCG@10; diff, 95% CI and paired p against 'compared_with')",
    res.drop(columns=["note"]).to_string(index=False), "",
    f"CEILING of a perfect re-ranker of the first stage ({first_label})", pd.DataFrame(diag).to_string(index=False), "",
    "Many variants are compared, so the best one's p-value is optimistic.",
    f"total {(time.perf_counter() - T0) / 60:.1f} min"])
(OUT / ("tables_xenc.txt" if XENC and XENC.exists() else "tables.txt")).write_text(text)
print("\n" + text)
