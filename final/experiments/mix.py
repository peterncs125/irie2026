"""Second half: choose which stored scores the ranker sees, then train it and rank.

    uv run python mix.py <out>                        survey: each new group added to the 14 scores
    uv run python mix.py <out> --mode combo  [--use A_post,C_rw] [--base all|none|<list>] [--drop <list>] [--rewriters N]
    uv run python mix.py <out> --mode ablate [--use A_post,C_rw] [--rewriters N]

The expensive part (scores) is already on disk, one file per group in cache/scores/:
    base_<rewriter>   the 14 scores of the final method for one rewriter model (written here on first use)
    A_post, A_rw      phrases against the windows of the three audio-text models       (ac_scores.py)
    B_post, B_rw      phrases against FineLAP frames                                   (b_scores.py)
    C_post, C_rw      phrases against caption sentences                                (ac_scores.py)
(_post: phrases taken from the post; _rw: from the 7B short description.)

Every score is optional, the 14 original ones included:
    --use   which new groups to add
    --base  which of the 14 to keep: all, none, or a comma-separated list
    --drop  which of the 14 to remove from that
A list entry is a family (audio_rewrite, audio_rewrite_post, adapter, caption_post, caption_rewrite,
log_duration), a model (clap_fusion_w10, clap_msa_w10, peav_large_w30, or a captioner tag) or one
full score name. --mode ablate removes one family, then one model, at a time.

This script only reads the stored scores, fits the logistic-regression ranker on the chosen columns
(5-fold out-of-fold on the training queries, as the final method) and writes the test ranking. The
new groups do not depend on which model wrote the rewrite, so with several rewriter models every
ranker gets the same extra columns and the rankers are averaged as before.
"""
import argparse
import pickle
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

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--mode", default="survey", choices=["survey", "combo", "ablate"])
ap.add_argument("--use", default="")
ap.add_argument("--base", default="all")
ap.add_argument("--drop", default="")
ap.add_argument("--rewriters", type=int, default=0)
args = ap.parse_args()
MODE = args.mode
if MODE == "survey" and (args.use or args.base != "all" or args.drop):
    MODE = "combo"
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
STORE = CACHE / "scores"
STORE.mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7 = cfg["rewrite_tag"]
BASE = list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
AUDIO_TAGS = sorted({n.split("@")[1] for n in BASE if "@" in n})
BIG = {"Qwen4_Q8_v2": "lab", "Qwen38_Q8_v2": "dense", "MuseGlimmer15_30B_Q8_low_v2": "glimmer"}
ALL_GROUPS = ["A_post", "A_rw", "B_post", "B_rw", "C_post", "C_rw"]


def split(name):
    """'adapter@clap_msa_w10' -> ('adapter', 'clap_msa_w10'); 'log_duration' -> ('log_duration', '')."""
    for sep in "@:":
        if sep in name:
            return tuple(name.split(sep, 1))
    return name, ""


FAMILIES = list(dict.fromkeys(split(n)[0] for n in BASE))
BASE_MODELS = list(dict.fromkeys(split(n)[1] for n in BASE if split(n)[1]))
ALL = tuple(range(len(BASE)))


def tokens(text):
    return [t.strip() for t in text.split(",") if t.strip()]


def match(names):
    bad = [t for t in names if t not in set(BASE) | set(FAMILIES) | set(BASE_MODELS)]
    assert not bad, f"unknown name(s) {bad}. Families: {FAMILIES}. Models: {BASE_MODELS}. Or a full score name: {BASE}"
    return [i for i, n in enumerate(BASE) if n in names or split(n)[0] in names or split(n)[1] in names]


def base_cols(base, drop):
    keep = list(ALL) if base == "all" else [] if base == "none" else match(tokens(base))
    out = set(match(tokens(drop)))
    return tuple(i for i in keep if i not in out)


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


def load_group(name):
    z = np.load(STORE / f"{name}.npz", allow_pickle=False)
    assert [str(c) for c in clip_ids] == list(z["clip_ids"]), f"{name}: clips do not match the corpus"
    assert [str(q) for q in train_ids] == list(z["train_ids"]) and [str(q) for q in test_ids] == list(z["test_ids"]), \
        f"{name}: queries do not match"
    return {"names": [str(n) for n in z["names"]], "train": z["train"].astype(float), "test": z["test"].astype(float)}


def base_group(rw):
    """The 14 scores of the final method for one rewriter, stored like the other groups."""
    name = "base_" + ("7b" if rw == RW7 else BIG[rw])
    if not (STORE / f"{name}.npz").exists():
        b = FeatureBuilder(dict(cfg, rewrite_tag=rw))
        f = {s: b.build(Q[s], BASE) for s in ("train", "test")}
        np.savez(STORE / f"{name}.npz", names=np.array(BASE), clip_ids=np.array([str(c) for c in clip_ids]),
                 train_ids=np.array([str(q) for q in train_ids]), test_ids=np.array([str(q) for q in test_ids]),
                 train=np.stack([f["train"][n] for n in BASE]).astype(np.float32),
                 test=np.stack([f["test"][n] for n in BASE]).astype(np.float32))
        print(f"[store] {name} written", flush=True)
    g = load_group(name)
    assert g["names"] == BASE, f"{name}: stored score names differ from configs/audio_final.yaml"
    return g


HAVE = [g for g in ALL_GROUPS if (STORE / f"{g}.npz").exists()]
G = {g: load_group(g) for g in HAVE}
B = {rw: base_group(rw) for rw in MODELS}
print(f"rewriter models: {len(MODELS)}; score groups on disk: {HAVE}", flush=True)
_rank = {}


def rank(rw, cols, groups):
    """Out-of-fold train scores and test scores of one ranker on the chosen columns."""
    key = (rw if cols else "", tuple(cols), tuple(groups))   # without the 14 scores every rewriter gives the same ranker
    if key not in _rank:
        x = {}
        for s in ("train", "test"):
            mats = [B[rw][s][i] for i in cols] + [m for g in groups for m in G[g][s]]
            x[s] = np.stack([ltr.zscore_rows(m) for m in mats], axis=-1)
        oof = ltr.out_of_fold_scores(x["train"], train_ids, qrels, clip_pos, n_folds=L["folds"], seed=L["seed"], **FIT)
        full = ltr.fit(x["train"], train_ids, qrels, clip_pos, seed=L["seed"], **FIT)
        _rank[key] = (oof, ltr.predict(full, x["test"]))
    return _rank[key]


def per_of(oof):
    return pd.Series({q: ndcg_at_10([clip_ids[c] for c in np.argsort(-oof[i])[:10]], qrels[q])
                      for i, q in enumerate(train_ids) if q in qrels}).reindex(scored)


def name_of(cols, groups):
    b = "all14" if tuple(cols) == ALL else "no_base" if not cols else f"base{len(cols)}of{len(BASE)}"
    return "+".join([b] + list(groups))


rows, per_query = [], {}


def run(label, cols, groups, n_models, ref):
    tag = "7b" if n_models == 1 else f"avg{n_models}"
    parts = [rank(rw, cols, groups) for rw in MODELS[:n_models]]
    oof, test = np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0)
    per = per_of(oof)
    per_query[(label, tag)] = per
    pd.DataFrame([(q, " ".join(clip_ids[c] for c in np.argsort(-test[i])[:10])) for i, q in enumerate(test_ids)],
                 columns=["query_id", "sound_ids"]).to_csv(OUT / f"submission_{label}__{tag}.csv", index=False)
    row = dict(variant=label, rankers=tag, scores=len(cols) + sum(len(G[g]["names"]) for g in groups),
               train_ndcg=round(float(per.mean()), 4), diff=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan)
    if label != ref:
        d, lo, hi, p = paired_test(per_query[(ref, tag)].to_numpy(), per.to_numpy())
        row.update(diff=round(float(d), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), p=round(float(p), 4))
    rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    extra = f"  vs {ref} {row['diff']:+.4f}  p={row['p']}" if label != ref else ""
    print(f"[{(time.perf_counter() - T0) / 60:5.1f} min] {label:30s} {tag:5s} {row['train_ndcg']:.4f}{extra}", flush=True)


sizes = [args.rewriters] if args.rewriters else sorted({1, len(MODELS)})
if args.rewriters > len(MODELS):
    print(f"only {len(MODELS)} rewriter models are in the cache: averaging {len(MODELS)} instead of {args.rewriters}", flush=True)
sizes = sorted({max(1, min(n, len(MODELS))) for n in sizes})
chosen = tokens(args.use)
missing = [g for g in chosen if g not in G]
assert not missing, f"not on disk: {missing}; available: {HAVE}"
notes = []

if MODE == "survey":
    REF, plan = "base", [("base", ALL, [])] + [(g, ALL, [g]) for g in HAVE]
    for letter in "ABC":
        pair = [g for g in HAVE if g.startswith(letter)]
        if len(pair) == 2:
            plan.append((f"{letter}_post+{letter}_rw", ALL, pair))
    for src in ("post", "rw"):
        trio = [g for g in HAVE if g.endswith(src)]
        if len(trio) > 1:
            plan.append(("+".join(trio), ALL, trio))
    if len(HAVE) > 2:
        plan.append((f"all_{len(HAVE)}_groups", ALL, HAVE))
    notes.append("diff and p compare with 'base' (the 14 scores only) in the same column.")
elif MODE == "combo":
    cols = base_cols(args.base, args.drop)
    assert cols or chosen, "nothing selected: --base none needs at least one group in --use"
    REF, plan = "all14", [("all14", ALL, [])]
    if name_of(cols, chosen) != "all14":
        plan.append((name_of(cols, chosen), cols, chosen))
    notes += ["diff and p compare with 'all14' (the 14 scores of the final method, nothing else) in the same column.",
              f"kept of the 14 scores ({len(cols)}): {[BASE[i] for i in cols]}",
              f"left out ({len(BASE) - len(cols)}): {[BASE[i] for i in ALL if i not in cols]}",
              f"new groups added: {chosen}"]
else:
    REF = name_of(ALL, chosen)
    plan = [(REF, ALL, chosen)]
    for kind, names in (("family", FAMILIES), ("model", BASE_MODELS)):
        for n in names:
            gone = match([n])
            plan.append((f"drop_{n}", tuple(i for i in ALL if i not in gone), chosen))
            notes.append(f"drop_{n} ({kind}) removes {len(gone)}: {[BASE[i] for i in gone]}")
    if chosen:
        plan.append((name_of((), chosen), (), chosen))
    notes.insert(0, f"diff and p compare with '{REF}' in the same column: negative = the system is worse without it.")

for n in sizes:
    for label, cols, groups in plan:
        run(label, cols, groups, n, REF)
if any(not cols for _, cols, _ in plan):
    notes.append("a row without any of the 14 scores is the same ranker for every rewriter model, so averaging changes nothing there.")

res = pd.DataFrame(rows)
wide = None
for n in sizes:
    tag = "7b" if n == 1 else f"avg{n}"
    part = res[res.rankers == tag].set_index("variant")[["scores", "train_ndcg", "diff", "p"]]
    part = part.rename(columns={c: f"{tag}_{c}" for c in part.columns if c != "scores"})
    wide = part if wide is None else wide.join(part.drop(columns="scores"))
blocks = [f"mode: {MODE}; rewriter models: {len(MODELS)}; score groups on disk: {HAVE}", "",
          "RESULTS (train, 5-fold out-of-fold nDCG@10). 7b = one ranker; avgN = N rankers averaged."] + notes + ["", wide.to_string(), ""]
if MODE == "survey":
    alone = [dict(group=g, score=n, train_ndcg_alone=round(float(per_of(G[g]["train"][i]).mean()), 4))
             for g in HAVE for i, n in enumerate(G[g]["names"])]
    if alone:
        blocks += ["EACH NEW SCORE ALONE (no ranker, nothing learned; the existing audio models reach about 0.15 to 0.25 this way)",
                   pd.DataFrame(alone).to_string(index=False), ""]
if MODE == "ablate":
    alone = [dict(score=n, train_ndcg_alone=round(float(per_of(B[RW7]["train"][i]).mean()), 4)) for i, n in enumerate(BASE)]
    blocks += ["EACH OF THE 14 SCORES ALONE (7B rewrite; no ranker, nothing learned)", pd.DataFrame(alone).to_string(index=False), ""]
blocks.append(f"total {(time.perf_counter() - T0) / 60:.1f} min")
text = "\n".join(blocks)
(OUT / "tables.txt").write_text(text)
print("\n" + text)
