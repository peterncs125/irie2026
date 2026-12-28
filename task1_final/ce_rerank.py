"""Re-order the first K clips of the selected system with a text cross-encoder (retrieve, then re-rank).

    uv run python -m task1_final.ce_rerank <output_folder> [--ft-dir DIR] [--judge judge.json] [--model BAAI/bge-reranker-v2-m3]
                               [--time-online 10] [--compare submitted.csv] [--stats]

The cross-encoder reads the forum post together with a clip's generated captions and gives one relevance
score per pair (it was trained on large text-ranking data, not on our labels). Each clip has captions from
two captioners; the two scores are averaged. New score inside the first K = z(first stage) + w * z(cross-encoder),
with w chosen on four folds and applied to the fifth. If a judge file is given, the audio judge's score is
added too with its own weight.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import KFold

from src.common.eval import ndcg_at_10
from src.common.paths import CACHE, ROOT
from src.significance import paired_test
from src.task1 import data
from src.task1.experts.caption_audio import load_captions
from src.task1.learning import ltr
from src.task1.query.text import clean

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tag", default="peav_large_w30")
ap.add_argument("--ft-dir", default="")
ap.add_argument("--judge", default="")
ap.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
ap.add_argument("--kmax", type=int, default=20)
ap.add_argument("--max-length", type=int, default=384)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--time-online", type=int, default=0)   # time this many test queries one at a time
ap.add_argument("--compare", default="")                # a submitted csv: is the re-run identical?
ap.add_argument("--stats", action="store_true")         # label and ranking statistics for the report
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
STORE = CACHE / "scores"
FTD = Path(args.ft_dir) if args.ft_dir else STORE
T0 = time.perf_counter()
cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
CAPTIONERS = sorted({n.split(":", 1)[1] for n in cfg["features"] if n.startswith("caption_")})
clip_ids = data.load_corpus().sound_id.tolist()
pos = {s: i for i, s in enumerate(clip_ids)}
pos_str = {str(s): i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
IDS = {"train": train_ids, "test": test_ids}
N = len(clip_ids)
W1 = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
KS = [k for k in (10, 20) if k <= args.kmax]


def load(path):
    z = np.load(path, allow_pickle=False)
    assert [str(q) for q in train_ids] == list(z["train_ids"]) and [str(q) for q in test_ids] == list(z["test_ids"]), path
    return {"train": z["train"].astype(float), "test": z["test"].astype(float)}


RW = [s for s in ["7b", "lab", "dense", "glimmer"] if (STORE / f"base_{s}.npz").exists() and (FTD / f"F_{args.tag}_{s}.npz").exists()]
oofs, tests, oofs14 = [], [], []
for s in RW:
    b, f = load(STORE / f"base_{s}.npz"), load(FTD / f"F_{args.tag}_{s}.npz")
    x = {sp: np.stack([ltr.zscore_rows(m) for m in list(b[sp]) + list(f[sp][:2])], axis=-1) for sp in ("train", "test")}
    oofs.append(ltr.out_of_fold_scores(x["train"], train_ids, qrels, pos, n_folds=L["folds"], seed=L["seed"], **FIT))
    tests.append(ltr.predict(ltr.fit(x["train"], train_ids, qrels, pos, seed=L["seed"], **FIT), x["test"]))
    if args.stats:
        x14 = np.stack([ltr.zscore_rows(m) for m in b["train"]], axis=-1)
        oofs14.append(ltr.out_of_fold_scores(x14, train_ids, qrels, pos, n_folds=L["folds"], seed=L["seed"], **FIT))
S = {"train": np.mean(oofs, axis=0), "test": np.mean(tests, axis=0)}
S14 = np.mean(oofs14, axis=0) if oofs14 else None
TOP = {sp: np.argsort(-S[sp], axis=1, kind="stable")[:, : args.kmax] for sp in S}
print(f"first stage ready ({len(RW)} rankers), {(time.perf_counter() - T0) / 60:.1f} min", flush=True)

# ---- cross-encoder scores for the first kmax clips of every query ------------------------------------------
caps = {c: load_captions(clip_ids, c) for c in CAPTIONERS}
DOC = {c: [" ".join(str(x) for x in caps[c][s])[:1500] for s in clip_ids] for c in CAPTIONERS}
QTXT = {sp: [clean(f"{r.title}. {r.query}")[:1500] for r in Q[sp].itertuples()] for sp in Q}
pairs, where = [], []
for sp in ("train", "test"):
    for i in range(len(IDS[sp])):
        for j, c in enumerate(TOP[sp][i]):
            for cap in CAPTIONERS:
                pairs.append((QTXT[sp][i], DOC[cap][c]))
                where.append((sp, i, j))


INFO = {}


def score_pairs(pairs):
    global tok, model, dev
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(dev).eval()
    if dev == "cuda":
        model.half()
    INFO["load_model_s"] = round(time.perf_counter() - t_load, 1)
    try:
        INFO["model_parameters"] = int(sum(p.numel() for p in model.parameters()))
    except Exception:
        INFO["model_parameters"] = None
    order = np.argsort([-(len(a) + len(b)) for a, b in pairs])               # long pairs first, similar lengths together
    out = np.zeros(len(pairs), dtype=np.float32)
    with torch.no_grad():
        for n, st in enumerate(range(0, len(order), args.batch)):
            idx = order[st: st + args.batch]
            enc = tok([pairs[k][0] for k in idx], [pairs[k][1] for k in idx], padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(dev)
            out[idx] = model(**enc).logits.float().view(-1).cpu().numpy()
            if n % 50 == 0:
                print(f"  cross-encoder {st + len(idx)}/{len(order)} pairs, {(time.perf_counter() - T0) / 60:.1f} min", flush=True)
    return out


t_ce = time.perf_counter()
raw = score_pairs(pairs)
CE_SECONDS = time.perf_counter() - t_ce
CE = {sp: np.zeros(TOP[sp].shape) for sp in TOP}
for v, (sp, i, j) in zip(raw, where):
    CE[sp][i, j] += v / len(CAPTIONERS)
gpu = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
CE_SECONDS -= INFO.get("load_model_s", 0.0)                 # scoring only; loading is reported separately
ONLINE = {}
if args.time_online:
    def one_query(i):                               # what the re-ranking adds for one new query: its first kmax clips, both captioners, one batch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        a = [QTXT["test"][i]] * (args.kmax * len(CAPTIONERS))
        b = [DOC[cap][c] for c in TOP["test"][i] for cap in CAPTIONERS]
        with torch.no_grad():
            enc = tok(a, b, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(dev)
            _ = model(**enc).logits.float().view(-1).cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - t
    one_query(0)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ts = [one_query(i) for i in range(min(args.time_online, len(test_ids)))]
    ONLINE = dict(n=len(ts), pairs_per_query=args.kmax * len(CAPTIONERS), mean_s=round(float(np.mean(ts)), 4), median_s=round(float(np.median(ts)), 4),
                  max_s=round(float(np.max(ts)), 4), gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0)
    print("ONLINE " + json.dumps(ONLINE), flush=True)
print(f"cross-encoder: {len(pairs)} pairs in {CE_SECONDS:.0f} s ({1000 * CE_SECONDS / len(pairs):.1f} ms per pair), GPU peak {gpu:.1f} GiB", flush=True)

JU = None
if args.judge and Path(args.judge).exists():
    judge = json.loads(Path(args.judge).read_text())
    JU = {}
    for sp in TOP:
        m = np.full(TOP[sp].shape, np.nan)
        for i, q in enumerate(IDS[sp]):
            d = judge.get(str(q), judge.get(q, {}))
            for j, c in enumerate(TOP[sp][i]):
                v = d.get(str(clip_ids[c]), d.get(clip_ids[c]))
                if v is not None:
                    m[i, j] = v
        JU[sp] = m
W2 = [0.0, 0.1, 0.2, 0.3] if JU is not None else [0.0]
scored = [i for i, q in enumerate(train_ids) if q in qrels]


def z(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def new_head(sp, i, k, w1, w2):
    head = TOP[sp][i, :k]
    new = z(S[sp][i, head]) + w1 * z(CE[sp][i, :k])
    if w2 > 0:
        j = JU[sp][i, :k]
        if np.isfinite(j).sum() >= 2:
            new = new + w2 * z(np.where(np.isfinite(j), j, np.nanmean(j)))
    return head[np.argsort(-new, kind="stable")]


def top_lists(sp, k, w1, w2):
    return [(list(new_head(sp, i, k, w1, w2)) + list(TOP[sp][i, k:]))[:10] for i in range(TOP[sp].shape[0])]


def ndcgs(k, w1, w2):
    tl = top_lists("train", k, w1, w2)
    return np.array([ndcg_at_10([clip_ids[c] for c in tl[i]], qrels[train_ids[i]]) for i in scored])


base = ndcgs(10, 0.0, 0.0)
rel_s, oth_s = [], []
for i in scored:
    for j, c in enumerate(TOP["train"][i, :10]):
        (rel_s if qrels[train_ids[i]].get(clip_ids[c], 0) > 0 else oth_s).append(CE["train"][i, j])
auc = float(np.mean([(a > b) + 0.5 * (a == b) for a in rel_s for b in oth_s])) if rel_s and oth_s else float("nan")

grid = {(k, a, b): ndcgs(k, a, b) for k in KS for a in W1 for b in W2}
folds = list(KFold(L["folds"], shuffle=True, random_state=L["seed"]).split(scored))
rows, NESTED, PICK, SUB = [], {}, {}, {}
for k in KS:
    for label, w2s in (("cross-encoder", [0.0]), ("cross-encoder + audio judge", W2)):
        if label.endswith("judge") and JU is None:
            continue
        cells = [(a, b) for a in W1 for b in w2s]
        per, picks = np.zeros(len(scored)), []
        for tr, held in folds:
            best = max(cells, key=lambda c: grid[(k, c[0], c[1])][tr].mean())
            per[held] = grid[(k, best[0], best[1])][held]
            picks.append(best)
        d, lo, hi, p = paired_test(base, per)
        NESTED[(label, k)] = per.copy()
        PICK[(label, k)] = {int(h): picks[n] for n, (tr, held) in enumerate(folds) for h in held}
        w_all = max(cells, key=lambda c: grid[(k, c[0], c[1])].mean())
        fn = f"submission_{label.replace(' + ', '_').replace(' ', '_').replace('-', '')}_first{k}__avg{len(RW)}.csv"
        tl = top_lists("test", k, w_all[0], w_all[1])
        SUB[(label, k)] = tl
        pd.DataFrame([(q, " ".join(clip_ids[c] for c in tl[i])) for i, q in enumerate(test_ids)], columns=["query_id", "sound_ids"]).to_csv(OUT / fn, index=False)
        rows.append(dict(reranker=label, first_k=k, honest_train_ndcg=round(float(per.mean()), 4), diff=round(float(d), 4), p=round(float(p), 4),
                         ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), wins=int((per > base + 1e-9).sum()), ties=int((np.abs(per - base) <= 1e-9).sum()),
                         losses=int((per < base - 1e-9).sum()), weights_per_fold=str(picks), weights_for_test=str(w_all),
                         in_sample_best=round(float(grid[(k, w_all[0], w_all[1])].mean()), 4), file=fn))

# ---- material for the report: comparisons, label and ranking statistics, re-run check, timing ---------------
EXTRA, REPRO = "", {}
if args.compare and Path(args.compare).exists() and ("cross-encoder", 20) in SUB:
    old = pd.read_csv(args.compare)
    old = {str(q): str(v).split() for q, v in zip(old.query_id, old.sound_ids)}
    new = {str(q): [str(clip_ids[c]) for c in SUB[("cross-encoder", 20)][i]] for i, q in enumerate(test_ids)}
    REPRO = dict(test_queries=len(old), same_top10_and_order=int(sum(old[q] == new.get(q) for q in old)), same_top10_set=int(sum(set(old[q]) == set(new.get(q, [])) for q in old)),
                 same_top1=int(sum(old[q][:1] == new.get(q, [])[:1] for q in old)))
    EXTRA += f"\n\nRE-RUN AGAINST THE SUBMITTED FILE: {REPRO}"
if args.stats:
    full = np.argsort(-S["train"], axis=1, kind="stable")
    full14 = np.argsort(-S14, axis=1, kind="stable")
    QR = [qrels[train_ids[i]] for i in scored]

    def cmp_row(name, a, b):
        d, lo, hi, p = paired_test(a, b)
        return dict(comparison=name, first=round(float(a.mean()), 4), second=round(float(b.mean()), 4), diff=round(float(d), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4),
                    p=round(float(p), 4), wins=int((b > a + 1e-9).sum()), ties=int((np.abs(b - a) <= 1e-9).sum()), losses=int((b < a - 1e-9).sum()))

    n14 = np.array([ndcg_at_10([clip_ids[c] for c in full14[i, :10]], qrels[train_ids[i]]) for i in scored])
    ce20, ce10 = NESTED[("cross-encoder", 20)], NESTED.get(("cross-encoder", 10))
    one = np.argsort(-oofs14[0], axis=1, kind="stable")[:, :10]            # the first rewriter's ranker alone (7B = the original system)
    n_one = np.array([ndcg_at_10([clip_ids[c] for c in one[i]], qrels[train_ids[i]]) for i in scored])
    cmp = [cmp_row(f"one ranker ({RW[0]}, 14 scores) -> average of {len(RW)} rankers (14 scores)", n_one, n14),
           cmp_row(f"one ranker ({RW[0]}, 14 scores) -> final (fine-tuning + cross-encoder on the first 20, nested)", n_one, NESTED[("cross-encoder", 20)]),
           cmp_row("14 scores -> selected system (14 + fine-tuned PE-AV text scores)", n14, base), cmp_row("selected system -> + cross-encoder on the first 20 (nested)", base, ce20),
           cmp_row("14 scores -> + fine-tuning + cross-encoder on the first 20 (nested)", n14, ce20)]
    if ce10 is not None:
        cmp.append(cmp_row("selected system -> + cross-encoder on the first 10 (nested)", base, ce10))

    def grades(n, order):
        return np.array([QR[n].get(clip_ids[c], -1) for c in order])

    # labels
    nj = np.array([len(q) for q in QR]); n2 = np.array([sum(g == 2 for g in q.values()) for q in QR])
    n1 = np.array([sum(g == 1 for g in q.values()) for q in QR]); n0 = np.array([sum(g == 0 for g in q.values()) for q in QR])
    lab = (f"training queries with labels: {len(scored)}; judgments per query: mean {nj.mean():.2f}, median {np.median(nj):.0f}, min {nj.min()}, max {nj.max()}; "
           f"per query on average {n2.mean():.2f} with grade 2, {n1.mean():.2f} with grade 1, {n0.mean():.2f} judged 0; share of all (query, clip) pairs that were judged: {100 * nj.sum() / (len(scored) * N):.2f}%")
    # who sits at each rank of the selected system
    G100 = np.stack([grades(n, full[i, :100]) for n, i in enumerate(scored)])
    bands = [("rank 1", 0, 1), ("ranks 2-5", 1, 5), ("ranks 6-10", 5, 10), ("top 10", 0, 10), ("ranks 11-20", 10, 20), ("ranks 21-50", 20, 50), ("ranks 51-100", 50, 100)]
    by_rank = pd.DataFrame([dict(ranks=b, judged_relevant=round(float((G100[:, lo:hi] > 0).mean()), 3), judged_0=round(float((G100[:, lo:hi] == 0).mean()), 3),
                                 not_judged=round(float((G100[:, lo:hi] < 0).mean()), 3), relevant_clips_per_query=round(float((G100[:, lo:hi] > 0).sum(1).mean()), 2)) for b, lo, hi in bands])
    nrel = np.maximum(n2 + n1, 1)
    recall = {k: round(float(((G100[:, :k] > 0).sum(1) / nrel).mean()), 3) for k in (10, 20, 50, 100)}
    first = np.array([np.argmax(g > 0) + 1 if (g > 0).any() else 0 for g in G100])
    where_first = dict(rank_1=int((first == 1).sum()), ranks_2_to_10=int(((first >= 2) & (first <= 10)).sum()), ranks_11_to_20=int(((first >= 11) & (first <= 20)).sum()),
                       ranks_21_to_100=int(((first >= 21)).sum()), beyond_100=int((first == 0).sum()))

    def oracle(k):                                   # the best nDCG@10 any re-ordering of the first k clips could reach
        out = []
        for n, i in enumerate(scored):
            head = full[i, :k]
            g = np.maximum(grades(n, head), 0)
            out.append(ndcg_at_10([clip_ids[c] for c in (list(head[np.argsort(-g, kind="stable")]) + list(full[i, k:10]))[:10]], qrels[train_ids[i]]))
        return round(float(np.mean(out)), 4)

    ceil = {k: oracle(k) for k in (10, 20, 50, 100)}

    def condensed(order_of):                         # only clips somebody judged stay in the ranking
        return np.array([ndcg_at_10([clip_ids[c] for c in order_of(n, i) if clip_ids[c] in QR[n]][:10], qrels[train_ids[i]]) for n, i in enumerate(scored)])

    def ce_order(n, i):
        w = PICK[("cross-encoder", 20)][n]
        return list(new_head("train", i, 20, w[0], w[1])) + list(full[i, 20:])

    c14, c16, cce = condensed(lambda n, i: full14[i]), condensed(lambda n, i: full[i]), condensed(ce_order)
    cmp += [cmp_row("judged clips only: 14 scores -> selected system", c14, c16), cmp_row("judged clips only: selected system -> + cross-encoder on the first 20", c16, cce)]
    pd.DataFrame(dict(query_id=[train_ids[i] for i in scored], ndcg_14_scores=n14, ndcg_selected=base, ndcg_ce_first20=ce20, judged_only_14=c14, judged_only_selected=c16, judged_only_ce=cce,
                      n_judged=nj, n_grade2=n2, n_grade1=n1, n_judged0=n0, rank_of_first_relevant=first)).round(5).to_csv(OUT / "per_query.csv", index=False)
    by_rank.to_csv(OUT / "by_rank.csv", index=False)
    pd.DataFrame(cmp).to_csv(OUT / "comparisons.csv", index=False)
    EXTRA += ("\n\nCOMPARISONS (train, out-of-fold; second minus first)\n" + pd.DataFrame(cmp).to_string(index=False)
              + "\n\nLABELS\n" + lab
              + "\n\nWHO SITS AT EACH RANK OF THE SELECTED SYSTEM (training queries)\n" + by_rank.to_string(index=False)
              + f"\nshare of a query's relevant clips found in the first K: {recall}"
              + f"\nrank of the first relevant clip (number of queries): {where_first}"
              + f"\nqueries with nDCG@10 = 0: {int((base == 0).sum())} of {len(base)}"
              + f"\nCEILING, a perfect re-ordering of the first K (selected system now {base.mean():.4f}): {ceil}")
INFO.update(model=args.model, pairs=len(pairs), batch_seconds=round(CE_SECONDS, 1), ms_per_pair_batched=round(1000 * CE_SECONDS / max(len(pairs), 1), 2), batch=args.batch, max_length=args.max_length,
            gpu_gib_batched=round(gpu, 2), online_per_query=ONLINE, rerun=REPRO, total_s=round(time.perf_counter() - T0, 1), gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
(OUT / "timing.json").write_text(json.dumps(INFO, indent=1))
insample = pd.DataFrame([dict(first_k=k, w_cross_encoder=a, w_judge=b, train_ndcg=round(float(v.mean()), 4)) for (k, a, b), v in grid.items()])
text = (f"RE-ORDER THE FIRST K WITH A TEXT CROSS-ENCODER ({args.model}); first stage = the selected system, {base.mean():.4f}\n"
        f"{len(pairs)} (post, captions) pairs scored in {CE_SECONDS:.0f} s = {1000 * CE_SECONDS / len(pairs):.1f} ms per pair, GPU peak {gpu:.1f} GiB\n"
        f"inside the top 10 the cross-encoder ranks a relevant clip above another clip {100 * auc:.1f}% of the time (50% = chance)\n\n"
        "HONEST ESTIMATE (weights chosen on four folds, applied to the fifth)\n" + pd.DataFrame(rows).to_string(index=False)
        + EXTRA + f"\n\nTIMING\n{json.dumps(INFO)}" + "\n\nEVERY WEIGHT (in-sample)\n" + insample.to_string(index=False) + f"\n\ntotal {(time.perf_counter() - T0) / 60:.1f} min")
pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
(OUT / "tables.txt").write_text(text)
print("\n" + text, flush=True)
