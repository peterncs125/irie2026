"""Per-query nDCG@10 of every stored score and of the rankers, for every rewriter model (training queries).

    uv run python ndcg_export.py <out.npz>

Reads cache/scores/base_<rewriter>.npz. Each of the 14 scores ranks the clips alone (no ranker); the ranker
is the usual logistic regression, 5-fold out-of-fold; averages are over the first 2, 3 ... rewriter models.
"""
import sys

import numpy as np
import yaml

from src.common.eval import ndcg_at_10
from src.common.paths import CACHE, ROOT
from src.task1 import data
from src.task1.learning import ltr

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7, BASE = cfg["rewrite_tag"], list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
BIG = {"Qwen4_Q8_v2": "lab", "Qwen38_Q8_v2": "dense", "MuseGlimmer15_30B_Q8_low_v2": "glimmer"}
clip_ids = data.load_corpus().sound_id.tolist()
pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
train_ids = data.load_queries("train").query_id.tolist()
keep = [i for i, q in enumerate(train_ids) if q in qrels]
qids = [train_ids[i] for i in keep]


def per(m):
    return np.array([ndcg_at_10([clip_ids[c] for c in np.argsort(-m[i])[:10]], qrels[train_ids[i]]) for i in keep], dtype=np.float32)


out = {"query_ids": np.array([str(q) for q in qids]), "score_names": np.array(BASE),
       "n_relevant": np.array([sum(g >= 1 for g in qrels[q].values()) for q in qids]),
       "n_judged": np.array([len(qrels[q]) for q in qids])}
oofs, done = [], []
for rw, short in [(RW7, "7b")] + list(BIG.items()):
    f = CACHE / "scores" / f"base_{short}.npz"
    if not f.exists():
        continue
    z = np.load(f, allow_pickle=False)
    tr = z["train"].astype(float)
    out[f"alone_{short}"] = np.stack([per(tr[j]) for j in range(len(BASE))])
    x = np.stack([ltr.zscore_rows(m) for m in tr], axis=-1)
    oof = ltr.out_of_fold_scores(x, train_ids, qrels, pos, n_folds=L["folds"], seed=L["seed"], C=L["C"], n_neg=L["n_neg"])
    out[f"ranker_{short}"] = per(oof)
    oofs.append(oof)
    done.append(short)
    if len(oofs) > 1:
        out[f"avg{len(oofs)}"] = per(np.mean(oofs, axis=0))
    print(f"{short}: ranker {out[f'ranker_{short}'].mean():.4f}" + (f"; average of {len(oofs)}: {out[f'avg{len(oofs)}'].mean():.4f}" if len(oofs) > 1 else ""), flush=True)
out["rewriters"] = np.array(done)
np.savez(sys.argv[1], **out)
print("saved", sys.argv[1], flush=True)
