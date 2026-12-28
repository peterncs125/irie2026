"""LoRA fine-tuning of one audio-text model's TEXT encoder on the training labels, then scoring with it.

    uv run python -m task1_final.lora_ft <output_folder> --tag peav_large_w30 --stage 2 --epochs 4 --rank 8 \
        --lr 1e-4 --keep 1.0 --rand-neg 32 [--save-lora] [--time-online 10] [--seed 0] [--probe]

(the command above is the setting of the final submissions; --tag may also be clap_fusion_w10 or clap_msa_w10)

What is trained: low-rank (LoRA) updates on the attention matrices of the text encoder. Everything else is
frozen, including the audio encoder, so the cached window vectors of the clips stay valid.

Loss, per training query: every clip people judged relevant must score higher than its negatives
(softmax over [positive, negatives] at temperature --tau, weighted by the grade). The negatives are
  --stage 1   only the clips people judged 0 for that query
  --stage 2   those, plus --rand-neg random clips that nobody judged relevant            (final setting)
  --stage 3   those, plus --hard-neg clips from the original model's ranks --hard-from..--hard-to
A clip's score is its best window; a query's score is the mean over its text pieces (the sentences of the
short description, and the post), exactly as in the system. Training text comes from every rewriter whose
rewrites are cached.

Keeping the old ability: a second loss (weight --keep) holds the embeddings of up to 4,000 caption
sentences close to the original encoder's. This stands in for replaying the model's own training data,
which we do not have.

Honest scores: five folds (the same split as the ranker). Every training query is embedded by a model that
was not trained on it; test queries are embedded by a model trained on all training queries.

Output, per rewriter, in cache/scores/F_<tag>_<rewriter>.npz: three scores per (query, clip)
  ft_rewrite, ft_rewrite_post   similarities from the fine-tuned encoder
  ft_adapter                    the query adapter refitted on the fine-tuned vectors
and, in <output_folder>, the ranker results for: the 14 scores; +3; the 3 replacing this model's own 3;
+2 (ft_rewrite and ft_rewrite_post). ONLY THE +2 VARIANT IS USED. The variants that contain ft_adapter give
inflated training scores when the fine-tuning is strong (label information crosses the folds through the
adapter; see docs/experiment_log.md), so their numbers are printed for the record and must not be trusted.

--probe trains on four folds only and reports seen and unseen queries separately (no files are written).
--save-lora keeps the LoRA matrices of the final model; --time-online N times N test queries one at a time.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.model_selection import KFold

from src.common.eval import ndcg_at_10
from src.common.paths import CACHE, ROOT
from src.significance import paired_test
from src.task1 import data
from src.task1.experts.audio_models import load_audio_model
from src.task1.experts.caption_audio import load_captions
from src.task1.learning import adapter, ltr
from src.task1.learning.features import FeatureBuilder
from src.task1.query.rewrite import load_rewrites
from src.task1.query.text import query_pieces

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tag", default="clap_fusion_w10")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--keep", type=float, default=1.0)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3])   # 1: negatives = clips judged 0; 2: + random clips; 3: + clips the original model ranks high
ap.add_argument("--rand-neg", type=int, default=32)
ap.add_argument("--hard-neg", type=int, default=16)
ap.add_argument("--hard-from", type=int, default=1)
ap.add_argument("--hard-to", type=int, default=100)
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--embed-batch", type=int, default=64)
ap.add_argument("--save-lora", action="store_true")                  # keep the LoRA matrices of the model trained on all training queries
ap.add_argument("--time-online", type=int, default=0)                # time this many test queries, one at a time, with the final model
ap.add_argument("--probe", action="store_true")                      # one split only: is it learned (seen queries) and does it carry over (unseen)?
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
STORE = CACHE / "scores"
T0 = time.perf_counter()
TIMES = {}                                                # seconds per phase, written to timing.json


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clock(name, t):
    sync()
    TIMES[name] = round(TIMES.get(name, 0.0) + time.perf_counter() - t, 3)


torch.manual_seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7, BASE = cfg["rewrite_tag"], list(cfg["features"])
L = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
FIT = dict(C=L["C"], n_neg=L["n_neg"])
BIG = {"Qwen4_Q8_v2": "lab", "Qwen38_Q8_v2": "dense", "MuseGlimmer15_30B_Q8_low_v2": "glimmer"}
clip_ids = data.load_corpus().sound_id.tolist()
pos = {s: i for i, s in enumerate(clip_ids)}
qrels = data.load_qrels()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
ROW = {s: {r.query_id: r for r in Q[s].itertuples()} for s in Q}


def short(rw):
    return "7b" if rw == RW7 else BIG[rw]


RW = {}
for rw in [RW7] + list(BIG):
    try:
        d = load_rewrites(rw)
        if all(q in d or str(q) in d for q in train_ids + test_ids) and (STORE / f"base_{short(rw)}.npz").exists():
            RW[rw] = d
    except FileNotFoundError:
        pass
assert RW7 in RW, "the 7B rewrites or cache/scores/base_7b.npz are missing (run cell 24 once)"


def pieces(split, q, rw):
    r = ROW[split][q]
    caps = RW[rw].get(q, RW[rw].get(str(q)))
    return query_pieces(r.title, r.query, "rewrite+title_query", caps), len(caps)      # the post is the last piece


index = FeatureBuilder(cfg)._index(args.tag)
M = torch.tensor(np.asarray(index.matrix, dtype=np.float32), device=dev)
starts = np.asarray(index.starts)
counts = np.diff(np.append(starts, M.shape[0]))
clip_of = torch.tensor(np.repeat(np.arange(len(clip_ids)), counts), device=dev)

wrap = load_audio_model(args.tag)
IS_CLAP = args.tag.startswith("clap")
if IS_CLAP:
    clap = wrap.model                              # laion_clap.CLAP_Module
    net = clap.model
    text_net = net.text_branch
else:                                              # PE-AV: text model + text-audio head, as in audio_models.PeAv
    net = wrap.model.audio_model
    text_net = net.text_model
    net.text_model.float()                         # trained in float32; the forward pass still runs in bf16 on the GPU
    net.text_audio_head.float()
net.to(dev)
for p in net.parameters():
    p.requires_grad_(False)


class LoRA(nn.Module):
    def __init__(self, base, r, alpha=16.0):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.a = nn.Parameter(torch.zeros(r, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.reset()

    def reset(self):
        nn.init.normal_(self.a, std=0.02)
        nn.init.zeros_(self.b)                       # starts as "no change"

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


lora = []
for name, mod in list(text_net.named_modules()):
    for child, lin in list(mod.named_children()):
        if not isinstance(lin, nn.Linear):
            continue
        roberta = name.endswith("attention.self") and child in ("query", "value")
        other = not IS_CLAP and ("attn" in name.split(".")[-1].lower() or "attention" in name.split(".")[-1].lower())
        if roberta or other:
            wrapped = LoRA(lin, args.rank).to(dev)
            setattr(mod, child, wrapped)
            lora.append(wrapped)
assert lora, "no attention layers found in the text encoder"
params = [p for m in lora for p in (m.a, m.b)]
TIMES["load_models_and_index_s"] = round(time.perf_counter() - T0, 3)
N_LORA, N_TEXT = sum(p.numel() for p in params), sum(p.numel() for n_, p in text_net.named_parameters() if not n_.endswith((".a", ".b")))
print(f"LoRA on {len(lora)} matrices, {sum(p.numel() for p in params):,} trainable numbers; rewriters used as text: {[short(r) for r in RW]}", flush=True)


def tokens(batch, short):
    if IS_CLAP:
        return clap.tokenizer(batch)
    if short:                                      # training only: long posts are cut to keep memory bounded
        try:
            return wrap.processor(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_tokens)
        except Exception:
            pass
    return wrap.processor(text=batch, return_tensors="pt", padding=True)


def embed(texts, grad=False):
    texts = list(texts)
    batch = texts * 2 if len(texts) == 1 else texts
    tok = tokens(batch, short=grad)
    ids, mask = tok["input_ids"].to(dev), tok["attention_mask"].to(dev)
    with torch.set_grad_enabled(grad):
        if IS_CLAP:                                # the same two steps as CLAP's own encode_text for a RoBERTa text branch
            x = net.text_projection(net.text_branch(input_ids=ids, attention_mask=mask)["pooler_output"])
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                out = net.text_model(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True)
                x = net.text_audio_head(out.hidden_states[-1][:, 0])
        e = F.normalize(x.float(), dim=-1)[: len(texts)]
    return e


def embed_np(texts):
    out = []
    for i in range(0, len(texts), args.embed_batch):
        out.append(embed(texts[i:i + args.embed_batch]).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def clip_scores(e):
    """(texts, D) -> (texts, clips): best window of every clip."""
    sims = e @ M.T
    out = torch.full((e.shape[0], len(clip_ids)), -1e4, device=dev)
    return out.scatter_reduce(1, clip_of.expand(e.shape[0], -1), sims, reduce="amax", include_self=False)


# ---- "replay" texts: caption sentences with the original encoder's vectors as targets -------------------
net.eval()
keep_texts = []
try:
    import re
    caps = load_captions(clip_ids, "audio-flamingo-3-hf_v1")
    for s in clip_ids:
        for c in caps[s]:
            keep_texts += [x.strip() for x in re.split(r"(?<=[.!?])\s+", str(c)) if 12 < len(x.strip()) < 200]
    keep_texts = sorted(set(keep_texts))[:4000]
except Exception as e:
    print(f"no caption sentences for the keep-loss ({type(e).__name__}); it is switched off", flush=True)
KEEP = torch.tensor(embed_np(keep_texts), device=dev) if keep_texts and args.keep > 0 else None
print(f"keep-loss sentences: {len(keep_texts)}", flush=True)

POS = {q: [(pos[s], float(g)) for s, g in qrels[q].items() if g >= 1 and s in pos] for q in train_ids if q in qrels}
NEG = {q: [pos[s] for s, g in qrels[q].items() if g == 0 and s in pos] for q in POS}
usable = [q for q in POS if POS[q] and (NEG[q] or args.stage > 1)]
REL = {q: set(c for c, _ in POS[q]) for q in POS}
print(f"training queries with at least one relevant clip and one clip judged 0: {len(usable)} of {len(POS)}", flush=True)


def train(queries, label):
    for m in lora:
        m.reset()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    qs = [q for q in queries if q in set(usable)]
    rws = list(RW)
    for ep in range(args.epochs):
        net.train()
        order, tot, n = rng.permutation(len(qs)), 0.0, 0
        for i in range(0, len(order), args.batch):
            batch = [qs[j] for j in order[i:i + args.batch]]
            texts, owner = [], []
            for k, q in enumerate(batch):
                p, _ = pieces("train", q, rws[rng.integers(len(rws))])
                texts += p
                owner += [k] * len(p)
            s = clip_scores(embed(texts, grad=True))
            owner_t = torch.tensor(owner, device=dev)
            loss = 0.0
            for k, q in enumerate(batch):
                sq = s[owner_t == k].mean(0)
                pi = torch.tensor([c for c, _ in POS[q]], device=dev)
                w = torch.tensor([g for _, g in POS[q]], device=dev)
                neg = list(NEG[q])
                if args.stage >= 2:                   # random clips that nobody judged relevant for this query
                    neg += [int(c) for c in rng.choice(len(clip_ids), size=args.rand_neg, replace=False) if int(c) not in REL[q]]
                if args.stage >= 3 and len(HARD[q]):  # clips the original model ranks high for this query (judged 0 or not judged)
                    neg += [int(c) for c in rng.choice(HARD[q], size=min(args.hard_neg, len(HARD[q])), replace=False)]
                ni = torch.tensor(sorted(set(neg)), device=dev)
                both = torch.cat([sq[pi][:, None], sq[ni][None, :].expand(len(pi), -1)], dim=1) / args.tau
                loss = loss + ((torch.logsumexp(both, dim=1) - both[:, 0]) * w).sum() / w.sum()   # each relevant clip against all its negatives
            loss = loss / len(batch)
            if KEEP is not None:
                pick = torch.tensor(rng.choice(len(keep_texts), size=32, replace=False), device=dev)
                new = embed([keep_texts[j] for j in pick.tolist()], grad=True)
                loss = loss + args.keep * (1 - (new * KEEP[pick]).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + float(loss), n + 1
        if ep in (0, args.epochs - 1):
            print(f"  [{label}] epoch {ep + 1}/{args.epochs}: loss {tot / max(n, 1):.4f}", flush=True)
    net.eval()


# ---- 5 folds for the training queries, one model on everything for the test queries ------------------
EMB = {rw: {"train": {}, "test": {}} for rw in RW}
ORIG = {rw: {} for rw in RW}                              # original encoder, to check the starting point
for m in lora:
    nn.init.zeros_(m.b)
for rw in RW:
    for q in train_ids:
        ORIG[rw][q] = embed_np(pieces("train", q, rw)[0])
labelled = [q for q in train_ids if q in qrels]


def raw_scores(e):
    return clip_scores(torch.tensor(e, device=dev)).mean(0).cpu().numpy()


HARD = {}
for q in labelled:                               # ranks hard-from..hard-to of the ORIGINAL model, relevant clips removed
    order_ = np.argsort(-raw_scores(ORIG[RW7][q]))[args.hard_from - 1:args.hard_to]
    HARD[q] = np.array([int(c) for c in order_ if int(c) not in REL[q]])


def measure(emb_of, queries):
    """nDCG@10 of the plain score (all text pieces), and how often a relevant clip beats a clip judged 0."""
    nd, won, pairs = [], 0, 0
    for q in queries:
        sc = raw_scores(emb_of(q))
        nd.append(ndcg_at_10([clip_ids[c] for c in np.argsort(-sc)[:10]], qrels[q]))
        for c, _ in POS[q]:
            for n_ in NEG[q]:
                won += sc[c] > sc[n_]
                pairs += 1
    return float(np.mean(nd)), won / max(pairs, 1)


if args.probe:
    tr, te = next(iter(KFold(n_splits=5, shuffle=True, random_state=0).split(labelled)))
    seen, unseen = [labelled[i] for i in tr], [labelled[i] for i in te]
    before = {name: measure(lambda q: ORIG[RW7][q], qs) for name, qs in (("seen", seen), ("unseen", unseen))}
    train(seen, f"probe, stage {args.stage}")
    after = {name: measure(lambda q: embed_np(pieces("train", q, RW7)[0]), qs) for name, qs in (("seen", seen), ("unseen", unseen))}
    row = dict(stage=args.stage, seen_queries=len(seen), unseen_queries=len(unseen))
    for name in ("seen", "unseen"):
        row.update({f"{name}_ndcg_before": round(before[name][0], 4), f"{name}_ndcg_after": round(after[name][0], 4),
                    f"{name}_beats_judged0_before": round(before[name][1], 3), f"{name}_beats_judged0_after": round(after[name][1], 3)})
    print("PROBE " + json.dumps(row), flush=True)
    (OUT / f"probe_stage{args.stage}.json").write_text(json.dumps(dict(row, settings=vars(args)), indent=1))
    raise SystemExit(0)
for f, (tr, te) in enumerate(KFold(n_splits=5, shuffle=True, random_state=0).split(labelled)):
    t_ = time.perf_counter()
    train([labelled[i] for i in tr], f"fold {f + 1}/5")
    clock("train_5_folds_s", t_)
    t_ = time.perf_counter()
    for rw in RW:
        for i in te:
            EMB[rw]["train"][labelled[i]] = embed_np(pieces("train", labelled[i], rw)[0])
    clock("embed_training_queries_s", t_)
    print(f"fold {f + 1}/5 done, {(time.perf_counter() - T0) / 60:.1f} min", flush=True)
t_ = time.perf_counter()
train(labelled, "all training queries")
clock("train_final_model_s", t_)
t_ = time.perf_counter()
for rw in RW:
    for q in test_ids:
        EMB[rw]["test"][q] = embed_np(pieces("test", q, rw)[0])
    for q in train_ids:                                   # a training query without labels, if any
        EMB[rw]["train"].setdefault(q, embed_np(pieces("train", q, rw)[0]))
clock("embed_test_queries_s", t_)
if args.save_lora:
    torch.save({f"{i}.{k}": getattr(m, k).detach().float().cpu() for i, m in enumerate(lora) for k in ("a", "b")}, OUT / "lora_full.pt")
    TIMES["lora_file_mb"] = round((OUT / "lora_full.pt").stat().st_size / 2**20, 2)
ONLINE = {}
if args.time_online:
    def one_query(q, rws):                        # what a new query costs on top of the base system: encode its texts, compare with every window
        sync()
        t = time.perf_counter()
        for rw in rws:
            p, n_caps = pieces("test", q, rw)
            sc = clip_scores(embed(p))
            _ = sc[:n_caps].mean(0), sc.mean(0)
        sync()
        return time.perf_counter() - t
    qs_ = test_ids[: args.time_online]
    for label, rws in (("one_ranker", [RW7]), (f"{len(RW)}_rankers", list(RW))):
        one_query(qs_[0], rws)                    # warm-up
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ts = [one_query(q, rws) for q in qs_]
        ONLINE[label] = dict(n=len(ts), mean_s=round(float(np.mean(ts)), 4), median_s=round(float(np.median(ts)), 4), max_s=round(float(np.max(ts)), 4),
                             gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0)
    print("ONLINE " + json.dumps(ONLINE), flush=True)
t_ = time.perf_counter()

# ---- scores in the store format ------------------------------------------------------------------------
NAMES = ["ft_rewrite", "ft_rewrite_post", "ft_adapter"]


def score_set(emb, rw):
    n_caps = {s: {q: pieces(s, q, rw)[1] for q in ids} for s, ids in (("train", train_ids), ("test", test_ids))}
    out = {}
    lam = cfg.get("adapter", {}).get("lam", 10.0)
    vec = adapter.adapted_vectors(index, {"train": emb["train"], "other": emb["test"]}, {"train": train_ids, "other": test_ids}, qrels, lam)
    for s, ids, key in (("train", train_ids, "train"), ("test", test_ids, "other")):
        a = np.stack([index.clip_scores(emb[s][q][: n_caps[s][q]]) for q in ids])
        b = np.stack([index.clip_scores(emb[s][q]) for q in ids])
        c = np.stack([index.clip_scores(x[None]) for x in vec[key]])
        out[s] = np.stack([a, b, c]).astype(np.float32)
    return out


def alone(m):
    return float(np.mean([ndcg_at_10([clip_ids[c] for c in np.argsort(-m[i])[:10]], qrels[q]) for i, q in enumerate(train_ids) if q in qrels]))


Fs, lines = {}, []
for rw in RW:
    Fs[rw] = score_set(EMB[rw], rw)
    np.savez(STORE / f"F_{args.tag}_{short(rw)}.npz", names=np.array(NAMES), clip_ids=np.array([str(c) for c in clip_ids]),
             train_ids=np.array([str(q) for q in train_ids]), test_ids=np.array([str(q) for q in test_ids]), **Fs[rw])
    z = np.load(STORE / f"base_{short(rw)}.npz", allow_pickle=False)
    names = [str(x) for x in z["names"]]
    before = score_set({"train": ORIG[rw], "test": EMB[rw]["test"]}, rw)["train"] if rw == RW7 else None
    for i, (new, old) in enumerate(zip(NAMES, (f"audio_rewrite@{args.tag}", f"audio_rewrite_post@{args.tag}", f"adapter@{args.tag}"))):
        lines.append(dict(rewriter=short(rw), score=new, alone_after=round(alone(Fs[rw]["train"][i]), 4),
                          stored_original=round(alone(z["train"][names.index(old)]), 4),
                          recomputed_before=round(alone(before[i]), 4) if before is not None else np.nan))
clock("build_score_tables_s", t_)
t_ = time.perf_counter()
print("\nEACH SCORE ALONE (train nDCG@10, no ranker). recomputed_before = this script's encoder before training, should equal stored_original\n"
      + pd.DataFrame(lines).to_string(index=False), flush=True)

# ---- in the ranker -----------------------------------------------------------------------------------
B = {}
for rw in RW:
    z = np.load(STORE / f"base_{short(rw)}.npz", allow_pickle=False)
    B[rw] = {"train": z["train"].astype(float), "test": z["test"].astype(float)}
fusion_cols = [i for i, n in enumerate(BASE) if n.endswith("@" + args.tag)]
VARIANTS = {"all14": lambda rw, s: list(B[rw][s]),
            "all14 + 3 fine-tuned": lambda rw, s: list(B[rw][s]) + list(Fs[rw][s]),
            "fine-tuned replace this model's 3": lambda rw, s: [m for i, m in enumerate(B[rw][s]) if i not in fusion_cols] + list(Fs[rw][s]),
            "all14 + fine-tuned rewrite and rewrite_post": lambda rw, s: list(B[rw][s]) + list(Fs[rw][s][:2])}
scored = [q for q in train_ids if q in qrels]
rows, per_q = [], {}
for n_models in sorted({1, len(RW)}):
    tag = "7b" if n_models == 1 else f"avg{n_models}"
    for label, cols in VARIANTS.items():
        oofs, tests = [], []
        for rw in list(RW)[:n_models]:
            x = {s: np.stack([ltr.zscore_rows(m) for m in cols(rw, s)], axis=-1) for s in ("train", "test")}
            oofs.append(ltr.out_of_fold_scores(x["train"], train_ids, qrels, pos, n_folds=L["folds"], seed=L["seed"], **FIT))
            tests.append(ltr.predict(ltr.fit(x["train"], train_ids, qrels, pos, seed=L["seed"], **FIT), x["test"]))
        oof, test = np.mean(oofs, axis=0), np.mean(tests, axis=0)
        per = np.array([ndcg_at_10([clip_ids[c] for c in np.argsort(-oof[i])[:10]], qrels[q]) for i, q in enumerate(train_ids) if q in qrels])
        per_q[(label, tag)] = per
        name = label.replace(" ", "_").replace("'", "").replace("+", "plus")
        pd.DataFrame([(q, " ".join(clip_ids[c] for c in np.argsort(-test[i])[:10])) for i, q in enumerate(test_ids)],
                     columns=["query_id", "sound_ids"]).to_csv(OUT / f"submission_{name}__{tag}.csv", index=False)
        row = dict(variant=label, rankers=tag, scores=x["train"].shape[-1], train_ndcg=round(float(per.mean()), 4), diff=np.nan, p=np.nan)
        if label != "all14":
            d, lo, hi, p = paired_test(per_q[("all14", tag)], per)
            b0 = per_q[("all14", tag)]
            row.update(diff=round(float(d), 4), p=round(float(p), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4),
                       wins=int((per > b0 + 1e-9).sum()), ties=int((np.abs(per - b0) <= 1e-9).sum()), losses=int((per < b0 - 1e-9).sum()))
        rows.append(row)
pd.DataFrame({f"{label} | {tag}": v for (label, tag), v in per_q.items()}, index=pd.Index(scored, name="query_id")).round(5).to_csv(OUT / "per_query_ndcg.csv")
text = ("RESULTS (train, 5-fold out-of-fold nDCG@10); diff and p against all14 of the same rankers\n" + pd.DataFrame(rows).to_string(index=False)
        + "\n\nEACH SCORE ALONE\n" + pd.DataFrame(lines).to_string(index=False)
        + f"\n\nsettings: {vars(args)}\nGPU peak {torch.cuda.max_memory_allocated() / 2**30 if dev == 'cuda' else 0:.1f} GiB; total {(time.perf_counter() - T0) / 60:.1f} min")
clock("rankers_all_variants_s", t_)
TIMES["total_s"] = round(time.perf_counter() - T0, 1)
info = dict(tag=args.tag, settings=vars(args), lora_matrices=len(lora), trainable_parameters=N_LORA, text_encoder_parameters=N_TEXT,
            trainable_share=round(N_LORA / max(N_TEXT, 1), 5), training_queries=len(labelled), rewriters=[short(r) for r in RW],
            windows=int(M.shape[0]), clips=len(clip_ids), seconds=TIMES, online_extra_per_query=ONLINE,
            gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0)
(OUT / "timing.json").write_text(json.dumps(info, indent=1))
print("TIMING " + json.dumps(info), flush=True)
(OUT / "tables.txt").write_text(text)
print("\n" + text, flush=True)
