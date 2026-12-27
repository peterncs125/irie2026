"""Step 1 of the pseudo-label idea: how reliable is the audio LLM judge where it is confident?

    uv run python judge_check.py <judge.json> <output_folder>

Uses only the 279 training queries (they have true labels) and files that already exist: the judge's
scores (xenc_scores.py: log P(yes) - log P(no) for the candidate clips of every query) and the stored
14 scores of the final method (cache/scores/base_*.npz). The only thing fitted is the usual ranker
(5-fold out-of-fold), which provides the ranks.

  1  the judge's score by true grade (2, 1, 0, not judged by people)
  2  how often a clip is relevant, by the ranker's rank
  3  several rules for "the judge is confident": how many pairs, how often they are relevant,
     and how many lie outside the ranker's top 10
  4  the pass / fail line, fixed in advance: confident clips at ranks 11-50 must be relevant
     more often than the ranker's own ranks 6-10 (the clips they would push out)
  5  confident "no" inside the ranker's top 10
  6  preview: a fixed bonus for confident clips among the top 50 (not nested: the best cell is optimistic)

"Relevant" = grade 1 or 2. Clips nobody judged count as not relevant, so every rate here is a lower
bound. The test queries are only counted (how many pairs a rule would select); nothing about a single
test query is printed.
"""
import json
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

JUDGE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()
cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7 = cfg["rewrite_tag"]
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
BIG = {"Qwen4_Q8_v2": "lab", "Qwen38_Q8_v2": "dense", "MuseGlimmer15_30B_Q8_low_v2": "glimmer"}
STORE = CACHE / "scores"
TOPK = 50

clip_ids = data.load_corpus().sound_id.tolist()
clip_pos = {s: i for i, s in enumerate(clip_ids)}
pos_by_str = {str(s): i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
N = len(clip_ids)


def load_base(rw):
    f = STORE / ("base_" + ("7b" if rw == RW7 else BIG[rw]) + ".npz")
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    assert [str(q) for q in train_ids] == list(z["train_ids"]) and [str(c) for c in clip_ids] == list(z["clip_ids"]), f.name
    return {"train": z["train"].astype(float), "test": z["test"].astype(float)}


B = {rw: b for rw in [RW7] + list(BIG) if (b := load_base(rw)) is not None}
assert RW7 in B, "cache/scores/base_7b.npz is missing: run cell 24 once first"


def stage(rw):
    x = {s: np.stack([ltr.zscore_rows(m) for m in B[rw][s]], axis=-1) for s in ("train", "test")}
    oof = ltr.out_of_fold_scores(x["train"], train_ids, qrels, clip_pos, n_folds=L["folds"], seed=L["seed"], **FIT)
    return oof, ltr.predict(ltr.fit(x["train"], train_ids, qrels, clip_pos, seed=L["seed"], **FIT), x["test"])


parts = [stage(rw) for rw in B]
FIRST = {"7b": parts[0]}
if len(parts) > 1:
    FIRST[f"avg{len(parts)}"] = (np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0))

judge = json.loads(JUDGE.read_text())


def judge_matrix(ids):
    m = np.full((len(ids), N), np.nan)
    for i, q in enumerate(ids):
        for s, v in judge.get(str(q), judge.get(q, {})).items():
            if str(s) in pos_by_str:
                m[i, pos_by_str[str(s)]] = v
    return m


keep = [i for i, q in enumerate(train_ids) if q in qrels and np.isfinite(judge_matrix([q])).any()]
ids = [train_ids[i] for i in keep]
J = judge_matrix(ids)                                   # (queries, clips), nan = the judge did not hear this pair
Jt = judge_matrix(test_ids)
G = np.full((len(ids), N), -1, dtype=int)               # true grade, -1 = nobody judged it
for i, q in enumerate(ids):
    for s, rel in qrels[q].items():
        if s in clip_pos:
            G[i, clip_pos[s]] = int(rel)
REL = G >= 1
known, known_t = np.isfinite(J), np.isfinite(Jt)


def zrow(m):
    mu, sd = np.nanmean(m, axis=1, keepdims=True), np.nanstd(m, axis=1, keepdims=True)
    return (m - mu) / np.where(sd > 0, sd, 1.0)


Z, Zt = zrow(J), zrow(Jt)
out = [f"training queries with labels and judge scores: {len(ids)} of {sum(q in qrels for q in train_ids)}; "
       f"judged pairs: {int(known.sum())} train ({known.sum() / len(ids):.0f} per query), {int(known_t.sum())} test; "
       f"rankers: {list(FIRST)}", ""]

# ---- 1. judge score by true grade -------------------------------------------------------------------
rows = []
for name, mask in (("grade 2", G == 2), ("grade 1", G == 1), ("grade 0", G == 0), ("not judged by people", G == -1)):
    m = mask & known
    rows.append(dict(true_label=name, pairs=int(m.sum()), mean_score=round(float(J[m].mean()), 3) if m.any() else np.nan,
                     median_score=round(float(np.median(J[m])), 3) if m.any() else np.nan,
                     mean_z_in_query=round(float(Z[m].mean()), 3) if m.any() else np.nan))


def auc(a_mask, b_mask):
    """How often a clip of group a gets a higher judge score than a clip of group b of the same query."""
    wins = total = 0.0
    for i in range(len(ids)):
        a, b = J[i][a_mask[i] & known[i]], J[i][b_mask[i] & known[i]]
        if len(a) and len(b):
            d = a[:, None] - b[None, :]
            wins += (d > 0).sum() + 0.5 * (d == 0).sum()
            total += d.size
    return round(wins / total, 3) if total else np.nan


out += ["1. THE JUDGE'S SCORE BY TRUE GRADE (score = log P(yes) - log P(no); z = standardised inside the query)",
        pd.DataFrame(rows).to_string(index=False),
        f"   within a query, the judge puts a relevant clip above another candidate {auc(REL, ~REL):.3f} of the time (0.5 = coin flip)",
        f"   relevant above a clip people judged 0: {auc(REL, G == 0)};  grade 2 above grade 1: {auc(G == 2, G == 1)}", ""]

# ---- ranks ---------------------------------------------------------------------------------------------
RANK = {}
for name, (oof, _) in FIRST.items():
    r = np.empty((len(ids), N), dtype=int)
    order = np.argsort(-oof[keep], axis=1)
    np.put_along_axis(r, order, np.arange(1, N + 1)[None, :].repeat(len(ids), 0), axis=1)
    RANK[name] = r
RANK_T = {}
for name, (_, test) in FIRST.items():
    r = np.empty((len(test_ids), N), dtype=int)
    np.put_along_axis(r, np.argsort(-test, axis=1), np.arange(1, N + 1)[None, :].repeat(len(test_ids), 0), axis=1)
    RANK_T[name] = r

BANDS = [("rank 1", 1, 1), ("ranks 2-5", 2, 5), ("ranks 6-10", 6, 10), ("ranks 11-20", 11, 20), ("ranks 21-50", 21, 50)]
rows = []
for name, r in RANK.items():
    for label, lo, hi in BANDS:
        m = (r >= lo) & (r <= hi)
        rows.append(dict(ranker=name, band=label, pairs=int(m.sum()), relevant=round(float(REL[m].mean()), 3),
                         judged_0=round(float((G[m] == 0).mean()), 3), not_judged=round(float((G[m] == -1).mean()), 3),
                         judge_heard=round(float(known[m].mean()), 2)))
out += ["2. HOW OFTEN A CLIP IS RELEVANT, BY THE RANKER'S RANK (out-of-fold ranker)", pd.DataFrame(rows).to_string(index=False), ""]

# ---- 3 / 4. rules for "confident yes" ----------------------------------------------------------------
raw = J[known]
P = {p: float(np.percentile(raw, p)) for p in (80, 90, 95, 98)}


def top_m(m_, k):
    filled = np.where(np.isfinite(m_), m_, -np.inf)
    kth = -np.sort(-filled, axis=1)[:, k - 1:k]
    return np.isfinite(m_) & (filled >= kth)


def rules(Jm, Zm):
    r = {f"top {k} of the query": top_m(Jm, k) for k in (1, 2, 3)}
    r.update({f"score >= {P[p]:.2f} (top {100 - p}% of pairs)": np.nan_to_num(Jm, nan=-np.inf) >= P[p] for p in (90, 95, 98)})
    r.update({f"z >= {t}": np.nan_to_num(Zm, nan=-np.inf) >= t for t in (1.5, 2.0)})
    r["top 1 of the query and score >= %.2f" % P[90]] = r["top 1 of the query"] & (np.nan_to_num(Jm, nan=-np.inf) >= P[90])
    return r


RULES, RULES_T = rules(J, Z), rules(Jt, Zt)
rows, verdict = [], []
for name, r in RANK.items():
    ref = float(REL[(r >= 6) & (r <= 10)].mean())
    base = float(REL[(r >= 11) & (r <= TOPK)].mean())
    for rule, m in RULES.items():
        inside, mid = m & (r <= 10), m & (r >= 11) & (r <= TOPK)
        mt = RULES_T[rule]
        row = dict(ranker=name, rule=rule, pairs=int(m.sum()), queries=int(m.any(axis=1).sum()),
                   relevant=round(float(REL[m].mean()), 3) if m.any() else np.nan,
                   grade2=round(float((G[m] == 2).mean()), 3) if m.any() else np.nan,
                   judged_0=round(float((G[m] == 0).mean()), 3) if m.any() else np.nan,
                   not_judged=round(float((G[m] == -1).mean()), 3) if m.any() else np.nan,
                   in_top10=int(inside.sum()), rel_in_top10=round(float(REL[inside].mean()), 3) if inside.any() else np.nan,
                   at_11_50=int(mid.sum()), rel_at_11_50=round(float(REL[mid].mean()), 3) if mid.any() else np.nan,
                   test_pairs=int(mt.sum()), test_queries=int(mt.any(axis=1).sum()))
        rows.append(row)
        if mid.any():
            p_mid = float(REL[mid].mean())
            se = (p_mid * (1 - p_mid) / mid.sum()) ** 0.5
            verdict.append(dict(ranker=name, rule=rule, confident_at_11_50=int(mid.sum()), relevant=round(p_mid, 3),
                                plus_minus=round(1.96 * se, 3), ranks_6_10=round(ref, 3), all_11_50=round(base, 3),
                                verdict="PASS" if p_mid - 1.96 * se > ref else "above, not sure" if p_mid > ref else "FAIL"))
out += ["3. RULES FOR 'THE JUDGE IS CONFIDENT THIS CLIP FITS' (training queries; test columns are counts only)",
        pd.DataFrame(rows).to_string(index=False), "",
        "4. PASS / FAIL: confident clips the ranker put at ranks 11-50, against the ranker's own ranks 6-10",
        "   PASS = relevant more often even at the low end of the +- range; 'above, not sure' = higher but within the range",
        pd.DataFrame(verdict).to_string(index=False), ""]

# ---- 5. confident "no" inside the top 10 ---------------------------------------------------------------
LOW = {p: float(np.percentile(raw, p)) for p in (10, 20, 30)}
rows = []
for name, r in RANK.items():
    top = (r <= 10) & known
    for p, t in LOW.items():
        no = top & (J <= t)
        rest = top & (J > t)
        rows.append(dict(ranker=name, rule=f"score <= {t:.2f} (lowest {p}% of pairs)", top10_pairs_marked=int(no.sum()),
                         relevant_if_marked=round(float(REL[no].mean()), 3) if no.any() else np.nan,
                         relevant_if_not=round(float(REL[rest].mean()), 3) if rest.any() else np.nan))
out += ["5. CONFIDENT 'NO' INSIDE THE RANKER'S TOP 10 (a useful 'no' marks clips that are rarely relevant)",
        pd.DataFrame(rows).to_string(index=False), ""]

# ---- 6. preview: a fixed bonus for confident clips among the top 50 ---------------------------------
WEIGHTS = (0.5, 1.0, 2.0, 4.0)
rows = []
for name, (oof, _) in FIRST.items():
    s = oof[keep]
    cand = np.argsort(-s, axis=1)[:, :TOPK]
    f = np.take_along_axis(s, cand, axis=1)
    f = (f - f.mean(axis=1, keepdims=True)) / f.std(axis=1, keepdims=True)

    def per(order):
        return np.array([ndcg_at_10([clip_ids[c] for c in order[i]], qrels[q]) for i, q in enumerate(ids)])

    ref = per(cand[:, :10])
    rows.append(dict(ranker=name, rule="(the ranker alone)", **{f"w={w}": round(float(ref.mean()), 4) for w in WEIGHTS}, best_diff=np.nan, p=np.nan))
    for rule, m in RULES.items():
        flag = np.take_along_axis(m, cand, axis=1).astype(float)
        res = {w: per(np.take_along_axis(cand, np.argsort(-(f + w * flag), axis=1, kind="stable")[:, :10], axis=1)) for w in WEIGHTS}
        best = max(WEIGHTS, key=lambda w: res[w].mean())
        d, lo, hi, p = paired_test(ref, res[best])
        rows.append(dict(ranker=name, rule=rule, **{f"w={w}": round(float(res[w].mean()), 4) for w in WEIGHTS},
                         best_diff=round(float(d), 4), p=round(float(p), 4)))
out += ["6. PREVIEW: nDCG@10 when confident clips among the ranker's top 50 get a bonus of w standard deviations",
        "   (best_diff and p are for the best w of the row, picked on these same queries: read them as an upper bound)",
        pd.DataFrame(rows).to_string(index=False), "", f"total {(time.perf_counter() - T0) / 60:.1f} min"]
text = "\n".join(out)
(OUT / "tables.txt").write_text(text)
print(text)
