"""Task 1 entry point: config -> rankings for every split."""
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
    """Zero-shot CLAP: cosine similarity between query text and clip windows.

    Config keys:
      text_mode    title | title_query | chunks | rewrite | rewrite+title_query
      rewrite_tag  which cached LLM rewrites to use (rewrite modes only)
      window_agg   max | mean         how a clip's 10 s windows combine
      piece_agg    mean | max         how a query's text pieces combine
      audio_tag    which cached audio embeddings to use
      reference    optional {alpha, k, text_mode}: mix in reference audio from the
                   k most similar train queries (see reference.py); text_mode picks
                   the text used to compare queries (default title_query)
    """
    from src.task1.clap import load_clap
    from src.task1.embed_audio import DEFAULT_TAG, load_window_embeddings
    from src.task1.rank import ClipIndex, embed_queries
    from src.task1.reference import ReferenceScorer, clip_vectors, fuse

    audio_tag = cfg.get("audio_tag", DEFAULT_TAG)
    index = ClipIndex(load_window_embeddings(data.load_corpus().sound_id.tolist(), audio_tag))

    def embed(split, mode):
        return embed_queries(data.load_queries(split), mode, load_clap, audio_tag, cfg.get("rewrite_tag"))

    ref_cfg = cfg.get("reference")
    if ref_cfg:
        ref_mode = ref_cfg.get("text_mode", "title_query")
        if ref_mode.startswith("rewrite") or ref_mode == "chunks":
            raise ValueError("reference.text_mode must give one piece per query (title or title_query)")
        train_q = embed("train", ref_mode)
        scorer = ReferenceScorer(
            train_q.keys(), np.stack([e[0] for e in train_q.values()]), data.load_qrels(),
            index.ids, clip_vectors(index), ref_cfg["k"])

    out = {}
    for split in SPLITS:
        q_embs = embed(split, cfg["text_mode"])
        ref_embs = embed(split, ref_mode) if ref_cfg else None
        out[split] = {}
        for q, e in q_embs.items():
            scores = index.clip_scores(e, cfg.get("window_agg", "max"), cfg.get("piece_agg", "mean"))
            if ref_cfg:
                scores = fuse(scores, scorer.scores(q, ref_embs[q][0]), ref_cfg["alpha"])
            out[split][q] = index.top_k(scores)
    return out


def run_fusion(cfg):
    """Learned combination of several scores, optionally followed by LLM re-ranking.

    Config keys (besides those the features need: caption_tag, rewrite_tag, reference):
      features   list of feature names (see features.py)
      ltr        optional {C, n_neg, folds, seed} for the logistic regression (ltr.py)
      rerank     optional {model, top_n, weight}: re-score the top_n with an LLM and mix
                 weight * LLM + (1 - weight) * fusion score (see rerank.py)
    Train rankings are out-of-fold, test rankings use a model fitted on all train queries.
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

    rcfg = cfg.get("rerank")
    if rcfg:
        return _rerank(cfg, rcfg, queries, scores, fb.clip_ids)
    return {s: {q: [fb.clip_ids[i] for i in np.argsort(-scores[s][qi])[:10]]
                for qi, q in enumerate(queries[s].query_id)} for s in SPLITS}


def _rerank(cfg, rcfg, queries, scores, clip_ids):
    from src.task1.caption_audio import load_captions
    from src.task1.rerank import DEFAULT_MODEL, Reranker, combine

    captions = load_captions(clip_ids, cfg["caption_tag"])
    reranker = Reranker(rcfg.get("model", DEFAULT_MODEL))
    top_n, weight = rcfg.get("top_n", 20), rcfg.get("weight", 0.5)
    out = {}
    for s in SPLITS:
        cands = {}
        for qi, r in enumerate(queries[s].itertuples()):
            idx = np.argsort(-scores[s][qi])[:top_n]
            cands[r.query_id] = (idx, r.title, r.query)
        pairs = [(q, clip_ids[i], t, p, captions[clip_ids[i]]) for q, (idx, t, p) in cands.items() for i in idx]
        llm = reranker.score(pairs)
        out[s] = {}
        for qi, (q, (idx, _, _)) in enumerate(cands.items()):
            mixed = combine(scores[s][qi][idx], [llm[(q, clip_ids[i])] for i in idx], weight)
            out[s][q] = [clip_ids[idx[j]] for j in np.argsort(-mixed)[:10]]
    return out
