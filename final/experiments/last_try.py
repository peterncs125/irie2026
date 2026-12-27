"""Last tries for Task 1, all with honest out-of-fold estimates (no fine-tuned adapter score anywhere).

    uv run python last_try.py <output_folder> [--ft-dirs dirA,dirB] [--bag 5] [--top 3]

Base: one ranker per rewriter model, averaged. Every variant keeps the fine-tuned PE-AV text scores
(ft_rewrite, ft_rewrite_post; averaged over the folders in --ft-dirs when several fine-tuning seeds exist).
  drops    remove scores the ablation marked as unhelpful for the averaged system
  prior    two clip-level scores learned from the training labels of OTHER folds only: how often a clip was
           judged relevant (grade-weighted) and how often it was judged 0, for other queries
  bag      the ranker is trained --bag times with different random negatives and folds, scores averaged
Each training query's prior comes from folds it is not in, so its own labels never reach its features.
"""
import argparse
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

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tag", default="peav_large_w30")
ap.add_argument("--ft-dirs", default="")          # folders holding F_<tag>_<rewriter>.npz; empty = cache/scores
ap.add_argument("--bag", type=int, default=5)
ap.add_argument("--top", type=int, default=3)     # how many of the best single-seed variants are also bagged
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
STORE = CACHE / "scores"
T0 = time.perf_counter()
cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
BASE = list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
clip_ids = data.load_corpus().sound_id.tolist()
pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
train_ids = data.load_queries("train").query_id.tolist()
test_ids = data.load_queries("test").query_id.tolist()
DIRS = [Path(d) for d in args.ft_dirs.split(",") if d] or [STORE]


def load(path):
    z = np.load(path, allow_pickle=False)
    assert [str(q) for q in train_ids] == list(z["train_ids"]) and [str(q) for q in test_ids] == list(z["test_ids"]), path
    return {"train": z["train"].astype(float), "test": z["test"].astype(float)}


RW = [s for s in ["7b", "lab", "dense", "glimmer"] if (STORE / f"base_{s}.npz").exists() and all((d / f"F_{args.tag}_{s}.npz").exists() for d in DIRS)]
assert RW, "no rewriter has both its base scores and the fine-tuned scores"
B = {s: load(STORE / f"base_{s}.npz") for s in RW}
FT = {}
for s in RW:                                       # the two fine-tuned text scores, averaged over fine-tuning seeds after per-query z-scoring
    runs = [load(d / f"F_{args.tag}_{s}.npz") for d in DIRS]
    FT[s] = {sp: [np.mean([ltr.zscore_rows(r[sp][i]) for r in runs], axis=0) for i in (0, 1)] for sp in ("train", "test")}
print(f"rewriter models: {RW}; fine-tuning runs averaged: {len(DIRS)}", flush=True)

# ---- clip prior from the training labels of other folds -------------------------------------------------
nc = len(clip_ids)


def counts(queries):
    rel, zero = np.zeros(nc), np.zeros(nc)
    for q in queries:
        for sid, g in qrels.get(q, {}).items():
            if sid in pos:
                if g > 0:
                    rel[pos[sid]] += g
                else:
                    zero[pos[sid]] += 1
    return np.log1p(rel), np.log1p(zero)


PRIOR = {"train": [np.zeros((len(train_ids), nc)), np.zeros((len(train_ids), nc))]}
for tr, held in KFold(L["folds"], shuffle=True, random_state=L["seed"]).split(train_ids):
    r, z = counts([train_ids[i] for i in tr])
    PRIOR["train"][0][held], PRIOR["train"][1][held] = r, z
r, z = counts(train_ids)
PRIOR["test"] = [np.tile(r, (len(test_ids), 1)), np.tile(z, (len(test_ids), 1))]
judged = sum(len(v) for v in qrels.values())
r_all, z_all = np.expm1(r), np.expm1(z)
print(f"labels: {judged} judgments; clips ever judged relevant {(r_all > 0).sum()}, of them for 2+ queries {(r_all >= 2).sum()}; "
      f"clips ever judged 0: {(z_all > 0).sum()}, of them 2+ times {(z_all >= 2).sum()}", flush=True)

# ---- variants -------------------------------------------------------------------------------------------
RAW_PEAV = {f"audio_rewrite@{args.tag}", f"audio_rewrite_post@{args.tag}"}
RAW1 = {n for n in BASE if n.startswith("audio_rewrite@")}
DUR = {"log_duration"}
VARIANTS = [  # label, scores dropped, fine-tuned scores, prior
    ("14 scores", set(), False, False),
    ("14 + ft (the selected system)", set(), True, False),
    ("ft replaces PE-AV's own two text scores", RAW_PEAV, True, False),
    ("14 + ft, no duration", DUR, True, False),
    ("ft replaces PE-AV's two, no duration", RAW_PEAV | DUR, True, False),
    ("14 + ft, no plain rewrite scores, no duration", RAW1 | DUR, True, False),
    ("14 + prior", set(), False, True),
    ("14 + ft + prior", set(), True, True),
    ("ft replaces PE-AV's two + prior", RAW_PEAV, True, True),
    ("ft replaces PE-AV's two, no duration + prior", RAW_PEAV | DUR, True, True),
]
scored = [q for q in train_ids if q in qrels]
rows, per_q, TEST = [], {}, {}


def run(label, drop, ft, prior, seeds):
    oofs, tests = [], []
    for s in RW:
        x = {}
        for sp in ("train", "test"):
            cols = [m for n, m in zip(BASE, B[s][sp]) if n not in drop] + (FT[s][sp] if ft else []) + (PRIOR[sp] if prior else [])
            x[sp] = np.stack([ltr.zscore_rows(m) for m in cols], axis=-1)
        for seed in seeds:
            oofs.append(ltr.out_of_fold_scores(x["train"], train_ids, qrels, pos, n_folds=L["folds"], seed=seed, **FIT))
            tests.append(ltr.predict(ltr.fit(x["train"], train_ids, qrels, pos, seed=seed, **FIT), x["test"]))
    oof, test = np.mean(oofs, axis=0), np.mean(tests, axis=0)
    per = np.array([ndcg_at_10([clip_ids[c] for c in np.argsort(-oof[i])[:10]], qrels[q]) for i, q in enumerate(train_ids) if q in qrels])
    name = label + ("" if len(seeds) == 1 else f" [bag {len(seeds)}]")
    per_q[name], TEST[name] = per, test
    row = dict(variant=name, scores=x["train"].shape[-1], train_ndcg=round(float(per.mean()), 4))
    for ref_name, ref in (("vs_14", "14 scores"), ("vs_selected", "14 + ft (the selected system)")):
        if ref in per_q and ref != name:
            d, lo, hi, p = paired_test(per_q[ref], per)
            row.update({ref_name: round(float(d), 4), "p_" + ref_name: round(float(p), 4)})
    rows.append(row)
    fn = "".join(c if c.isalnum() else "_" for c in name).strip("_")
    while "__" in fn:
        fn = fn.replace("__", "_")
    row["file"] = f"submission_{fn}__avg{len(RW)}.csv"
    pd.DataFrame([(q, " ".join(clip_ids[c] for c in np.argsort(-test[i])[:10])) for i, q in enumerate(test_ids)],
                 columns=["query_id", "sound_ids"]).to_csv(OUT / row["file"], index=False)
    print(f"[{(time.perf_counter() - T0) / 60:4.1f} min] {name:58s} {row['train_ndcg']:.4f}", flush=True)


for label, drop, ft, prior in VARIANTS:
    run(label, drop, ft, prior, [L["seed"]])
if args.bag > 1:
    best = sorted(rows[2:], key=lambda r: -r["train_ndcg"])[: args.top]
    keep = ["14 + ft (the selected system)"] + [r["variant"] for r in best]
    for label, drop, ft, prior in VARIANTS:
        if label in keep:
            run(label, drop, ft, prior, list(range(args.bag)))
pd.DataFrame({k: v for k, v in per_q.items()}, index=pd.Index(scored, name="query_id")).round(5).to_csv(OUT / "per_query_ndcg.csv")
text = (f"LAST TRIES (train, 5-fold out-of-fold nDCG@10, average of {len(RW)} rankers); fine-tuning runs averaged: {len(DIRS)}\n"
        + pd.DataFrame(rows).to_string(index=False) + f"\n\ntotal {(time.perf_counter() - T0) / 60:.1f} min")
pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
(OUT / "tables.txt").write_text(text)
print("\n" + text, flush=True)
