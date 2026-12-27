"""Rankers that use the fine-tuned scores of several audio-text models at once.

    uv run python ft_mix.py <output_folder> [--tags peav_large_w30,clap_fusion_w10,clap_msa_w10]

Reads cache/scores/base_<rewriter>.npz and cache/scores/F_<tag>_<rewriter>.npz (written by lora_ft.py; the
file holds the LAST fine-tuning run of that model). For every tag that has its files, and for all of them
together: the 14 scores + the 2 fine-tuned text scores, + all 3, and the 3 replacing that model's own 3.
5-fold out-of-fold on the training queries; one ranker for 7B and the average over the rewriter models.
"""
import argparse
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

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tags", default="peav_large_w30,clap_fusion_w10,clap_msa_w10")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
STORE = CACHE / "scores"
T0 = time.perf_counter()
cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7, BASE = cfg["rewrite_tag"], list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
SHORT = ["7b", "lab", "dense", "glimmer"]
clip_ids = data.load_corpus().sound_id.tolist()
pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
train_ids = data.load_queries("train").query_id.tolist()
test_ids = data.load_queries("test").query_id.tolist()


def load(name):
    z = np.load(STORE / f"{name}.npz", allow_pickle=False)
    assert [str(q) for q in train_ids] == list(z["train_ids"]) and [str(q) for q in test_ids] == list(z["test_ids"]), name
    return {"train": z["train"].astype(float), "test": z["test"].astype(float)}


TAGS = [t for t in args.tags.split(",") if t and (STORE / f"F_{t}_7b.npz").exists()]
assert TAGS, "no fine-tuned scores found: run the fine-tuning cell first"
RW = [s for s in SHORT if (STORE / f"base_{s}.npz").exists() and all((STORE / f"F_{t}_{s}.npz").exists() for t in TAGS)]
B = {s: load(f"base_{s}") for s in RW}
Fs = {(t, s): load(f"F_{t}_{s}") for t in TAGS for s in RW}
print(f"fine-tuned models found: {TAGS}; rewriter models: {RW}", flush=True)


def cols(rw, split, tags, mode):
    own = [i for i, n in enumerate(BASE) if any(n.endswith("@" + t) for t in tags)] if mode == "replace" else []
    out = [m for i, m in enumerate(B[rw][split]) if i not in own]
    for t in tags:
        out += list(Fs[(t, rw)][split][:2] if mode == "plus2" else Fs[(t, rw)][split])
    return out


PLAN = [("all14", [], "plus2")]
for t in TAGS:
    PLAN += [(f"+2 {t}", [t], "plus2")]
if len(TAGS) > 1:
    PLAN += [("+2 of every fine-tuned model", TAGS, "plus2"), ("+3 of every fine-tuned model", TAGS, "plus3"),
             ("every fine-tuned model replaces its own 3", TAGS, "replace")]
    for i in range(len(TAGS)):
        for j in range(i + 1, len(TAGS)):
            PLAN.append((f"+2 {TAGS[i]} and {TAGS[j]}", [TAGS[i], TAGS[j]], "plus2"))
rows, per_q = [], {}
for n_models in sorted({1, len(RW)}):
    tag = "7b" if n_models == 1 else f"avg{n_models}"
    for label, tags, mode in PLAN:
        oofs, tests = [], []
        for rw in RW[:n_models]:
            x = {s: np.stack([ltr.zscore_rows(m) for m in cols(rw, s, tags, mode)], axis=-1) for s in ("train", "test")}
            oofs.append(ltr.out_of_fold_scores(x["train"], train_ids, qrels, pos, n_folds=L["folds"], seed=L["seed"], **FIT))
            tests.append(ltr.predict(ltr.fit(x["train"], train_ids, qrels, pos, seed=L["seed"], **FIT), x["test"]))
        oof, test = np.mean(oofs, axis=0), np.mean(tests, axis=0)
        per = np.array([ndcg_at_10([clip_ids[c] for c in np.argsort(-oof[i])[:10]], qrels[q]) for i, q in enumerate(train_ids) if q in qrels])
        per_q[(label, tag)] = per
        name = label.replace("+", "plus").replace(" ", "_")
        pd.DataFrame([(q, " ".join(clip_ids[c] for c in np.argsort(-test[i])[:10])) for i, q in enumerate(test_ids)],
                     columns=["query_id", "sound_ids"]).to_csv(OUT / f"submission_{name}__{tag}.csv", index=False)
        row = dict(variant=label, rankers=tag, scores=x["train"].shape[-1], train_ndcg=round(float(per.mean()), 4), diff=np.nan, p=np.nan)
        if label != "all14":
            d, lo, hi, p = paired_test(per_q[("all14", tag)], per)
            row.update(diff=round(float(d), 4), p=round(float(p), 4))
        rows.append(row)
        print(f"[{(time.perf_counter() - T0) / 60:4.1f} min] {label:45s} {tag:5s} {row['train_ndcg']:.4f}", flush=True)
text = ("RESULTS (train, 5-fold out-of-fold nDCG@10); diff and p against all14 of the same rankers\n" + pd.DataFrame(rows).to_string(index=False)
        + f"\n\ntotal {(time.perf_counter() - T0) / 60:.1f} min")
(OUT / "tables.txt").write_text(text)
print("\n" + text, flush=True)
