"""Task 1 entry point: config -> rankings for every split.

Methods:
    random   random clips (sanity floor)
    clap     zero-shot CLAP: one text representation of the query vs every clip
    fusion   a learned weighted combination of several scores (see features.py, ltr.py)
"""
import numpy as np

from src.random_baseline import rank_random
from src.task1 import data

SPLITS = ["train", "test"]


def run(cfg):
    """Returns {split: {query_id: [sound_ids, best first]}}."""
    method = cfg["method"]
    if method == "random":
        ids = data.load_corpus().sound_id.tolist()
        return {s: rank_random(data.load_queries(s).query_id, ids, cfg.get("seed", 0)) for s in SPLITS}
    if method == "clap":
        return run_clap(cfg)
    if method == "fusion":
        return run_fusion(cfg)
    raise ValueError(f"unknown task1 method: {method}")


def run_clap(cfg):
    """Zero-shot audio-text model: cosine similarity between query text and each clip's best window.

    The method is named after CLAP, but any model in audio_models.py works via audio_tag.
    Config keys:
      text_mode    title | title_query | rewrite | rewrite+title_query  (see text.py)
      rewrite_tag  which cached LLM rewrites to use (rewrite modes only)
      audio_tag    audio model + window (audio_models.py), default clap_fusion_w10
      feedback     optional {k, beta}: pseudo-relevance feedback from the top k clips,
                   mixed in with weight beta (see ClipIndex.feedback_scores)
      adapter      optional {lam, beta}: learned query adapter (adapter.py); beta is the
                   weight of the adapted score (1 = adapted only). Train scores out-of-fold.
      finetune     optional {beta, epochs, layers, lr, ...}: CLAP text side fine-tuned on the
                   train labels (finetune.py); beta is the weight of the fine-tuned score.
                   Train scores out-of-fold.
    """
    from src.task1.embed_audio import DEFAULT_TAG, load_window_embeddings
    from src.task1.rank import ClipIndex, embed_queries, with_feedback, zscore

    audio_tag = cfg.get("audio_tag", DEFAULT_TAG)
    index = ClipIndex(load_window_embeddings(data.load_corpus().sound_id.tolist(), audio_tag))
    queries = {s: data.load_queries(s) for s in SPLITS}
    embs = {s: embed_queries(queries[s], cfg["text_mode"], audio_tag, cfg.get("rewrite_tag")) for s in SPLITS}

    tuned = None
    if cfg.get("finetune"):
        from src.task1.finetune import finetuned_embeddings
        from src.task1.rank import query_texts
        pieces = {s: query_texts(queries[s], cfg["text_mode"], cfg.get("rewrite_tag")) for s in SPLITS}
        ft_cfg = {k: v for k, v in cfg["finetune"].items() if k != "beta"}
        tuned = finetuned_embeddings(index, pieces, data.load_qrels(), ft_cfg)

    adapted = None
    if cfg.get("adapter"):
        from src.task1.adapter import adapted_vectors
        adapted = adapted_vectors(index, embs, {s: queries[s].query_id.tolist() for s in SPLITS},
                                  data.load_qrels(), cfg["adapter"]["lam"])

    out = {}
    for split in SPLITS:
        fb = cfg.get("feedback")
        out[split] = {}
        for qi, q in enumerate(queries[split].query_id):
            e = embs[split][q]
            scores = index.clip_scores(e)
            if tuned is not None:
                beta = cfg["finetune"].get("beta", 1.0)
                scores = (1 - beta) * zscore(scores) + beta * zscore(index.clip_scores(tuned[split][q]))
            if adapted is not None:
                beta = cfg["adapter"].get("beta", 1.0)
                scores = (1 - beta) * zscore(scores) + beta * zscore(index.clip_scores(adapted[split][qi][None]))
            if fb:
                scores = with_feedback(index, e, scores, fb["k"], fb["beta"])
            out[split][q] = index.top_k(scores)
    return out


def run_fusion(cfg):
    """Learned combination of several scores per (query, clip) pair.

    Config keys (besides those the features need: caption_tag, rewrite_tag, reference):
      features   list of feature names (see features.py)
      ltr        optional {C, n_neg, folds, seed} for the logistic regression (ltr.py)
      rerank     optional {top_n, weight}: an audio-language model listens to the top_n clips
                 and judges each against the post (audio_rerank.py); its score is mixed in
                 as weight * LLM + (1 - weight) * fusion, both z-scored over the top_n
    Train rankings are out-of-fold; test rankings use a model fitted on all train queries.
    With a single feature this simply ranks by that feature, which is how the
    one-score comparison runs (e.g. audio_d2q_max) are expressed.
    """
    from src.task1 import ltr
    from src.task1.features import FeatureBuilder

    names = cfg["features"]
    lcfg = {"C": 1.0, "n_neg": 20, "folds": 5, "seed": 0, **cfg.get("ltr", {})}
    fit_kw = dict(C=lcfg["C"], n_neg=lcfg["n_neg"])
    fb = FeatureBuilder(cfg)
    clip_pos = {s: i for i, s in enumerate(fb.clip_ids)}
    qrels = data.load_qrels()

    queries = {s: data.load_queries(s) for s in SPLITS}
    X = {s: ltr.stack_features(fb.build(queries[s], names), names) for s in SPLITS}
    train_ids = queries["train"].query_id.tolist()
    scores = {
        "train": ltr.out_of_fold_scores(X["train"], train_ids, qrels, clip_pos,
                                        n_folds=lcfg["folds"], seed=lcfg["seed"], **fit_kw),
    }
    full = ltr.fit(X["train"], train_ids, qrels, clip_pos, seed=lcfg["seed"], **fit_kw)
    scores["test"] = ltr.predict(full, X["test"])
    print("fusion weights:", dict(zip(names, np.round(full.coef_[0], 3))))

    if cfg.get("rerank"):
        return _audio_rerank(cfg["rerank"], fb, queries, scores)
    return {s: {q: [fb.clip_ids[i] for i in np.argsort(-scores[s][qi])[:10]]
                for qi, q in enumerate(queries[s].query_id)} for s in SPLITS}


def _audio_rerank(rcfg, fb, queries, scores):
    from src.task1.audio_rerank import AudioReranker, listen_offset
    from src.task1.rank import zscore

    reranker = AudioReranker()
    top_n, weight = rcfg.get("top_n", 20), rcfg.get("weight", 0.5)
    durations = fb.corpus.duration_s.to_numpy()
    out = {}
    for s in SPLITS:
        embs = fb._clap_queries(queries[s], "rewrite+title_query")
        cands, pairs = {}, []
        for qi, r in enumerate(queries[s].itertuples()):
            idx = np.argsort(-scores[s][qi])[:top_n]
            cands[r.query_id] = idx
            q_vec = embs[r.query_id].mean(axis=0)
            for c in idx:
                win = fb.index.matrix[fb.index.starts[c]:fb.index.starts[c] + fb.index.counts[c]]
                offset = listen_offset(int(np.argmax(win @ q_vec)), durations[c])
                pairs.append((r.query_id, fb.clip_ids[c], r.title, r.query, offset))
        llm = reranker.score(pairs)
        out[s] = {}
        for qi, (q, idx) in enumerate(cands.items()):
            llm_scores = np.array([llm[(q, fb.clip_ids[c])] for c in idx])
            mixed = (1 - weight) * zscore(scores[s][qi][idx]) + weight * zscore(llm_scores)
            out[s][q] = [fb.clip_ids[idx[j]] for j in np.argsort(-mixed)[:10]]
    return out
