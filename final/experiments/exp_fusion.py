"""Compare feature sets for the Task 1 ranker on the training queries.

    uv run python exp_fusion.py <output_folder> [oea_audio_tag]

Every variant is scored exactly like the final method (src/task1/pipeline.py, run_fusion):
5-fold out-of-fold logistic regression on the 279 training queries, nDCG@10 per query, and a
paired test against the baseline (src/significance.py). The baseline is the 14 features of
configs/audio_final.yaml, so its score must equal the score of the audio_final run.

Extra features tried here (none of them needs a new model at query time):
  owa_*        order statistics over the experts' z-scores of a clip (max, mean of the top 3, min):
               an ordered weighted average learned by the same logistic regression
  piecemax_*   an audio-text model's score with the best text piece instead of the mean of the pieces
If embeddings of the OEA model exist (oea_embed.py), these are added as well:
  audio_*@<oea tag>, adapter@<oea tag>   the same four scores the other audio-text models give
  oeacap_post / oeacap_rewrite           post or rewrite matched against the clip captions with
                                         OEA's text encoder (text-to-text)
"""
import json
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
from src.task1.learning.features import AUDIO_MODES, FeatureBuilder

OUT = Path(sys.argv[1])
OEA = sys.argv[2] if len(sys.argv) > 2 else "oea_qwen7b_cl_w30"
OUT.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW = cfg["rewrite_tag"]
BASE = list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
AUDIO_TAGS = sorted({n.split("@")[1] for n in BASE if "@" in n})
CAP_TAGS = sorted({n.split(":")[1] for n in BASE if ":" in n})

fb = FeatureBuilder(cfg)
clip_ids = fb.clip_ids
clip_pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids = Q["train"].query_id.tolist()
test_ids = Q["test"].query_id.tolist()
scored = [q for q in train_ids if q in qrels]
_raw = {}


def text_cache(tag, mode):
    name = f"{tag}_{mode}" + (f"_{RW}" if mode.startswith("rewrite") else "")
    return CACHE / "text" / f"{name}.pkl"


def have_text(tag, mode):
    p = text_cache(tag, mode)
    if not p.exists():
        return False
    cached = pickle.loads(p.read_bytes())
    return all(q in cached for q in train_ids + test_ids)


def have_audio(tag):
    d = CACHE / "audio" / tag
    return d.is_dir() and all((d / f"{s}.npy").exists() for s in clip_ids)


def piece_scores(queries, mode, tag):
    """Like FeatureBuilder._audio, but a clip keeps its best text piece instead of the mean."""
    embs, index = fb._query_embs(queries, mode, tag), fb._index(tag)
    out = np.empty((len(queries), len(clip_ids)))
    for i, q in enumerate(queries.query_id):
        per_piece = np.maximum.reduceat(embs[q] @ index.matrix.T, index.starts, axis=1)
        out[i] = per_piece.max(axis=0)
    return out


def oea_caption(queries, kind, cap_tag):
    docs = pickle.loads((CACHE / "text" / f"{OEA}_capdocs_{cap_tag}.pkl").read_bytes())
    D = np.stack([docs[s] for s in clip_ids])
    if kind == "post":
        e = pickle.loads(text_cache(OEA, "title_query").read_bytes())
        V = np.stack([e[q][0] for q in queries.query_id])
    else:
        e = pickle.loads((CACHE / "text" / f"{OEA}_joinrw_{RW}.pkl").read_bytes())
        V = np.stack([e[q] for q in queries.query_id])
    return V @ D.T


def raw(split, name):
    """(n_queries, n_clips) scores of one feature, before the per-query z-score."""
    key = (split, name)
    if key not in _raw:
        queries = Q[split]
        if name.startswith("piecemax_"):
            base, tag = name[len("piecemax_"):].split("@")
            _raw[key] = piece_scores(queries, AUDIO_MODES[base], tag)
        elif name.startswith("oeacap_"):
            kind, cap_tag = name.split(":")
            _raw[key] = oea_caption(queries, kind.split("_")[1], cap_tag)
        else:
            _raw[key] = fb.build(queries, [name])[name]
    return _raw[key]


def design(split, names, owa_members=None):
    """(n_queries, n_clips, n_features), every feature z-scored per query as in ltr.stack_features."""
    cols = [ltr.zscore_rows(raw(split, n)) for n in names]
    if owa_members:
        z = np.stack([ltr.zscore_rows(raw(split, n)) for n in owa_members], axis=-1)
        s = -np.sort(-z, axis=-1)  # each clip's expert scores, highest first
        cols += [ltr.zscore_rows(s[..., 0]), ltr.zscore_rows(s[..., :3].mean(axis=-1)), ltr.zscore_rows(s[..., -1])]
    return np.stack(cols, axis=-1)


def ndcg_rows(scores, ids):
    return pd.Series({q: ndcg_at_10([clip_ids[i] for i in np.argsort(-scores[qi])[:10]], qrels[q])
                      for qi, q in enumerate(ids) if q in qrels})


results, per_query, weights = [], {}, {}


def run_variant(label, names, owa_members=None):
    t = time.perf_counter()
    fit_kw = dict(C=L["C"], n_neg=L["n_neg"])
    x_train = design("train", names, owa_members)
    oof = ltr.out_of_fold_scores(x_train, train_ids, qrels, clip_pos, n_folds=L["folds"], seed=L["seed"], **fit_kw)
    per = ndcg_rows(oof, train_ids).reindex(scored)
    per_query[label] = per
    full = ltr.fit(x_train, train_ids, qrels, clip_pos, seed=L["seed"], **fit_kw)
    test_scores = ltr.predict(full, design("test", names, owa_members))
    pd.DataFrame([(q, " ".join(clip_ids[i] for i in np.argsort(-test_scores[qi])[:10]))
                  for qi, q in enumerate(test_ids)], columns=["query_id", "sound_ids"]
                 ).to_csv(OUT / f"submission_{label}.csv", index=False)
    cols = list(names) + (["owa_max", "owa_top3", "owa_min"] if owa_members else [])
    weights[label] = dict(zip(cols, np.round(full.coef_[0], 3).tolist()))
    row = dict(variant=label, features=len(cols), train_ndcg=round(float(per.mean()), 4))
    if "base" in per_query and label != "base":
        d, lo, hi, p = paired_test(per_query["base"].to_numpy(), per.to_numpy())
        row.update(vs_base=round(float(d), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4),
                   p=round(float(p), 4))
    results.append(row)
    print(f"{label:28s} {row['train_ndcg']:.4f}" + (f"  vs base {row['vs_base']:+.4f}  p={row['p']}"
                                                     if "vs_base" in row else "")
          + f"   ({time.perf_counter() - t:.0f}s)", flush=True)


def zero_shot_table():
    """One model alone, no learning: how good is each audio-text model on each kind of query text?"""
    rows = []
    for tag in AUDIO_TAGS + ([OEA] if have_audio(OEA) else []):
        row = {"model": tag}
        for mode in ("title_query", "rewrite", "rewrite+title_query"):
            if have_text(tag, mode):
                embs, index = fb._query_embs(Q["train"], mode, tag), fb._index(tag)
                s = np.stack([index.clip_scores(embs[q]) for q in train_ids])
                row[mode] = round(float(ndcg_rows(s, train_ids).mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


experts = [n for n in BASE if n != "log_duration"]
piece = [f"piecemax_{b}@{t}" for t in AUDIO_TAGS for b in ("audio_rewrite", "audio_rewrite_post")]

print(f"{len(train_ids)} train queries, {len(test_ids)} test queries, {len(clip_ids)} clips, rewrite {RW}")
run_variant("base", BASE)
run_variant("owa", BASE, experts)
run_variant("piecemax", BASE + piece)
run_variant("owa_piecemax", BASE + piece, experts)

oea_ready = have_audio(OEA) and all(have_text(OEA, m) for m in ("title_query", "rewrite", "rewrite+title_query"))
if oea_ready:
    oea = [f"audio_post@{OEA}", f"audio_rewrite@{OEA}", f"audio_rewrite_post@{OEA}", f"adapter@{OEA}"]
    cap_ok = all((CACHE / "text" / f"{OEA}_capdocs_{c}.pkl").exists() for c in CAP_TAGS) \
        and (CACHE / "text" / f"{OEA}_joinrw_{RW}.pkl").exists()
    oea_cap = [f"oeacap_{k}:{c}" for c in CAP_TAGS for k in ("post", "rewrite")] if cap_ok else []
    run_variant("oea", BASE + oea)
    if oea_cap:
        run_variant("oea_cap", BASE + oea + oea_cap)
    run_variant("oea_cap_owa", BASE + oea + oea_cap, experts + oea + oea_cap)
    run_variant("oea_cap_owa_piecemax", BASE + oea + oea_cap + piece, experts + oea + oea_cap)
    # What is left if nothing is generated at query time: no LLM rewrite, only encoders.
    no_llm = [f"audio_post@{OEA}"] + [f"caption_post:{c}" for c in CAP_TAGS] \
        + [f"oeacap_post:{c}" for c in CAP_TAGS if cap_ok] + ["log_duration"]
    run_variant("no_llm_oea_only", no_llm)
else:
    print(f"(no complete embeddings for {OEA} yet: its variants are skipped)")

res = pd.DataFrame(results)
res.to_csv(OUT / "results.csv", index=False)
pd.DataFrame(per_query).to_csv(OUT / "per_query.csv", index_label="query_id")
(OUT / "weights.json").write_text(json.dumps(weights, indent=1))
zs = zero_shot_table()
zs.to_csv(OUT / "zero_shot.csv", index=False)

print("\n=== RESULTS (train, 5-fold out-of-fold nDCG@10; vs_base with 95% CI and paired p) ===")
print(res.to_string(index=False))
print("\n=== ONE MODEL ALONE, NO LEARNING (train nDCG@10) ===")
print(zs.to_string(index=False))
print("\nSeveral variants are compared, so the best one's p-value is optimistic.")
print("wrote", OUT)
