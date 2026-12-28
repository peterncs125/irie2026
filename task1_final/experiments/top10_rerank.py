"""Re-order only the first K clips of the selected system with the audio LLM judge's yes/no score.

    uv run python top10_rerank.py <judge.json> <output_folder> [--ft-dir cache/ft_keep/peav_small]

First stage: the selected system (one ranker per rewriter on the 14 scores + the two fine-tuned PE-AV text
scores, averaged; 5-fold out-of-fold on the training queries). Second stage: among the first K clips of a
query, new score = z(first-stage score) + w * z(judge score), both standardised inside those K clips.
Clips outside the first K keep their place, so nothing can enter or leave the top K.
The judge (Qwen2.5-Omni yes/no, xenc_scores.py) is not trained; the only number chosen is w. Its honest
estimate is nested: w is picked on four folds of training queries and applied to the fifth.
"""
import argparse
import json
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
ap.add_argument("judge")
ap.add_argument("out")
ap.add_argument("--tag", default="peav_large_w30")
ap.add_argument("--ft-dir", default="")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
STORE = CACHE / "scores"
FTD = Path(args.ft_dir) if args.ft_dir else STORE
T0 = time.perf_counter()
cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
clip_ids = data.load_corpus().sound_id.tolist()
pos = {s: i for i, s in enumerate(clip_ids)}
pos_str = {str(s): i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
train_ids = data.load_queries("train").query_id.tolist()
test_ids = data.load_queries("test").query_id.tolist()
N = len(clip_ids)
WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 1e6]      # 1e6 = the judge alone decides the order
KS = [5, 10, 20]


def load(path):
    z = np.load(path, allow_pickle=False)
    assert [str(q) for q in train_ids] == list(z["train_ids"]) and [str(q) for q in test_ids] == list(z["test_ids"]), path
    return {"train": z["train"].astype(float), "test": z["test"].astype(float)}


RW = [s for s in ["7b", "lab", "dense", "glimmer"] if (STORE / f"base_{s}.npz").exists() and (FTD / f"F_{args.tag}_{s}.npz").exists()]
oofs, tests = [], []
for s in RW:
    b, f = load(STORE / f"base_{s}.npz"), load(FTD / f"F_{args.tag}_{s}.npz")
    x = {sp: np.stack([ltr.zscore_rows(m) for m in list(b[sp]) + list(f[sp][:2])], axis=-1) for sp in ("train", "test")}
    oofs.append(ltr.out_of_fold_scores(x["train"], train_ids, qrels, pos, n_folds=L["folds"], seed=L["seed"], **FIT))
    tests.append(ltr.predict(ltr.fit(x["train"], train_ids, qrels, pos, seed=L["seed"], **FIT), x["test"]))
S = {"train": np.mean(oofs, axis=0), "test": np.mean(tests, axis=0)}
print(f"first stage ready ({len(RW)} rankers), {(time.perf_counter() - T0) / 60:.1f} min", flush=True)

judge = json.loads(Path(args.judge).read_text())


def judge_matrix(ids):
    m = np.full((len(ids), N), np.nan)
    for i, q in enumerate(ids):
        for s, v in judge.get(str(q), judge.get(q, {})).items():
            if str(s) in pos_str:
                m[i, pos_str[str(s)]] = v
    return m


J = {"train": judge_matrix(train_ids), "test": judge_matrix(test_ids)}
scored = [i for i, q in enumerate(train_ids) if q in qrels]


def z(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def top_lists(split, k, w):
    """First 10 clips of every query after re-ordering the first k."""
    out = []
    for i in range(S[split].shape[0]):
        order = np.argsort(-S[split][i], kind="stable")[: max(k, 10)]
        head = order[:k]
        j = J[split][i, head]
        if np.isfinite(j).sum() >= 2 and w > 0:
            jf = np.where(np.isfinite(j), j, np.nanmean(j))           # a clip the judge did not hear gets the average, i.e. no push
            new = z(S[split][i, head]) + w * z(jf)
            head = head[np.argsort(-new, kind="stable")]
        out.append(list(head) + list(order[k:]))
    return [o[:10] for o in out]


def ndcgs(k, w):
    tl = top_lists("train", k, w)
    return np.array([ndcg_at_10([clip_ids[c] for c in tl[i]], qrels[train_ids[i]]) for i in scored])


base = ndcgs(10, 0.0)
cover = {sp: float(np.mean([np.isfinite(J[sp][i, np.argsort(-S[sp][i])[:10]]).mean() for i in range(S[sp].shape[0])])) for sp in ("train", "test")}
rel_j, other_j = [], []
for i in scored:                                                       # does the judge tell relevant from the rest inside the top 10?
    for c in np.argsort(-S["train"][i])[:10]:
        if np.isfinite(J["train"][i, c]):
            (rel_j if qrels[train_ids[i]].get(clip_ids[c], 0) > 0 else other_j).append(J["train"][i, c])
auc = float(np.mean([(a > b) + 0.5 * (a == b) for a in rel_j for b in other_j])) if rel_j and other_j else float("nan")

rows, grid = [], {}
for k in KS:
    for w in WEIGHTS:
        per = ndcgs(k, w)
        grid[(k, w)] = per
        d, lo, hi, p = paired_test(base, per)
        rows.append(dict(first_k=k, w="judge only" if w > 1e5 else w, train_ndcg=round(float(per.mean()), 4), diff=round(float(d), 4), p=round(float(p), 4),
                         wins=int((per > base + 1e-9).sum()), losses=int((per < base - 1e-9).sum())))
nested = []
folds = list(KFold(L["folds"], shuffle=True, random_state=L["seed"]).split(scored))
for k in KS:
    per, picks = np.zeros(len(scored)), []
    for tr, held in folds:
        w = max(WEIGHTS, key=lambda w_: grid[(k, w_)][tr].mean())
        per[held] = grid[(k, w)][held]
        picks.append("judge only" if w > 1e5 else w)
    d, lo, hi, p = paired_test(base, per)
    w_all = max(WEIGHTS, key=lambda w_: grid[(k, w_)].mean())
    nested.append(dict(first_k=k, honest_train_ndcg=round(float(per.mean()), 4), diff=round(float(d), 4), p=round(float(p), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4),
                       w_per_fold=str(picks), w_for_test="judge only" if w_all > 1e5 else w_all, in_sample_best=round(float(grid[(k, w_all)].mean()), 4)))
    if w_all > 0:
        tl = top_lists("test", k, w_all)
        pd.DataFrame([(q, " ".join(clip_ids[c] for c in tl[i])) for i, q in enumerate(test_ids)], columns=["query_id", "sound_ids"]).to_csv(OUT / f"submission_rerank_first{k}__avg{len(RW)}.csv", index=False)
changed = {k: int(sum(a != b for a, b in zip(top_lists("test", k, n["w_for_test"] if n["w_for_test"] != "judge only" else 1e6), top_lists("test", k, 0.0)))) for k, n in zip(KS, nested)}
text = (f"RE-ORDER THE FIRST K WITH THE JUDGE (train nDCG@10; first stage = the selected system, {base.mean():.4f})\n"
        f"judge score available for {100 * cover['train']:.0f}% of the top-10 clips on train, {100 * cover['test']:.0f}% on test; "
        f"inside the top 10 the judge ranks a relevant clip above another clip {100 * auc:.1f}% of the time (50% = chance)\n\n"
        "HONEST ESTIMATE (w chosen on four folds, applied to the fifth)\n" + pd.DataFrame(nested).to_string(index=False)
        + f"\ntest queries whose top 10 order changes: {changed}\n\nEVERY WEIGHT (in-sample; the best cell is optimistic)\n" + pd.DataFrame(rows).to_string(index=False)
        + f"\n\ntotal {(time.perf_counter() - T0) / 60:.1f} min")
pd.DataFrame(nested).to_csv(OUT / "results.csv", index=False)
(OUT / "tables.txt").write_text(text)
print("\n" + text, flush=True)
