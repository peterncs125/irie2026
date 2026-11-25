"""Per-(query, clip) scores ("features") that the learned fusion combines.

Every feature is a (n_queries, n_clips) array. Available names:
    clap_title_query   CLAP: title + body text vs best 10 s window
    clap_rewrite_tq    CLAP: LLM captions + title/body pieces vs best window (needs rewrite_tag)
    cap_post           bge-m3: whole post vs the clip's generated captions (needs caption_tag)
    cap_rewrite        bge-m3: LLM rewrite vs the clip's captions (needs rewrite_tag, caption_tag)
    qcap_post, qcap_rewrite   the same two with Qwen3-Embedding-4B instead of bge-m3
    d2q_max            bge-m3: whole post vs the clip's best-matching pseudo-request
                       (doc2query.py; needs caption_tag, optional d2q_tag)
    d2q_mean           same, averaged over the clip's pseudo-requests
    ref                reference audio from similar train queries (see reference.py)
    feedback           pseudo-relevance feedback: similarity to the sound of the top
                       clips of clap_rewrite_tq (ClipIndex.feedback_scores; feedback.k)
    clip_prior         log(1 + number of *other* train queries the clip was relevant for)
    adapter            CLAP score of the learned adapted query vector (adapter.py;
                       adapter.lam), out-of-fold for train queries
    clap_finetuned     CLAP score with the text side fine-tuned on the train labels
                       (finetune.py; settings under finetune), out-of-fold for train queries
    log_duration       log clip length; lets the model learn a length preference

A CLAP-style score or the adapter can use another audio model by adding "@<audio_tag>", e.g.
clap_rewrite_tq@peav_large_w30 or adapter@clap_msa_w10 (audio tags in audio_models.py); its embeddings must be cached.
A caption score can use another captioner by adding ":<caption_tag>", e.g.
cap_post:audio-flamingo-3-hf_v1; without it, the config's caption_tag is used.
"""
import numpy as np

from src.task1 import data


class FeatureBuilder:
    def __init__(self, cfg):
        from src.task1.embed_audio import DEFAULT_TAG, load_window_embeddings
        from src.task1.rank import ClipIndex

        self.cfg = cfg
        self.audio_tag = cfg.get("audio_tag", DEFAULT_TAG)
        self.corpus = data.load_corpus()
        self.clip_ids = self.corpus.sound_id.tolist()
        self.index = ClipIndex(load_window_embeddings(self.clip_ids, self.audio_tag))
        self._ref = None
        self._cap_docs = {}
        self._d2q = None
        self._indices = {self.audio_tag: self.index}

    # --- helpers -----------------------------------------------------------------

    def _clap_queries(self, queries, mode, tag=None):
        from src.task1.rank import embed_queries
        return embed_queries(queries, mode, tag or self.audio_tag, self.cfg.get("rewrite_tag"))

    def _index(self, tag):
        if tag not in self._indices:
            from src.task1.embed_audio import load_window_embeddings
            from src.task1.rank import ClipIndex
            self._indices[tag] = ClipIndex(load_window_embeddings(self.clip_ids, tag))
        return self._indices[tag]

    def _clap(self, queries, mode, tag=None):
        tag = tag or self.audio_tag
        embs, index = self._clap_queries(queries, mode, tag), self._index(tag)
        return np.stack([index.clip_scores(embs[q]) for q in queries.query_id])

    def _caption_docs(self, tag=None, embedder=None):
        from src.task1.caption_index import DEFAULT_EMBEDDER, embed_clip_docs
        tag, embedder = tag or self.cfg["caption_tag"], embedder or DEFAULT_EMBEDDER
        if (tag, embedder) not in self._cap_docs:
            from src.task1.caption_audio import load_captions
            self._cap_docs[(tag, embedder)] = embed_clip_docs(load_captions(self.clip_ids, tag), tag, embedder)
        return self._cap_docs[(tag, embedder)]

    def _d2q_scores(self, queries):
        """(max, mean) over each clip's pseudo-requests of their similarity to the post."""
        from src.task1.caption_index import embed_requests, max_and_mean_per_clip
        from src.task1.doc2query import d2q_tag, load_requests
        if self._d2q is None:
            tag = self.cfg.get("d2q_tag") or d2q_tag(caption_tag=self.cfg["caption_tag"])
            self._d2q = embed_requests(load_requests(tag), self.clip_ids, tag)
        matrix, owner = self._d2q
        return max_and_mean_per_clip(self._bge_queries(queries, "post") @ matrix.T, owner)

    def _bge_queries(self, queries, kind, embedder=None):
        from src.task1.caption_index import DEFAULT_EMBEDDER, embed_query_texts, post_text
        embedder = embedder or DEFAULT_EMBEDDER
        if kind == "post":
            texts = {r.query_id: post_text(r.title, r.query) for r in queries.itertuples()}
        else:
            from src.task1.rewrite import load_rewrites
            rw = load_rewrites(self.cfg["rewrite_tag"])
            texts = {q: " ".join(rw[q]) for q in queries.query_id}
            kind = f"rewrite_{self.cfg['rewrite_tag']}"
        return embed_query_texts(texts, kind, embedder)

    def _reference(self, queries):
        from src.task1.reference import ReferenceScorer, clip_vectors
        ref_cfg = self.cfg.get("reference", {})
        # Query-to-query similarity: bge-m3 on the whole post, or CLAP on the first 77 tokens.
        neighbours = ref_cfg.get("neighbours", "bge")

        def q_embs(qs):
            if neighbours == "bge":
                return self._bge_queries(qs, "post")
            e = self._clap_queries(qs, "title_query")
            return np.stack([e[q][0] for q in qs.query_id])

        if self._ref is None:
            train = data.load_queries("train")
            self._ref = ReferenceScorer(train.query_id, q_embs(train), data.load_qrels(),
                                        self.clip_ids, clip_vectors(self.index), ref_cfg.get("k", 5))
        embs = q_embs(queries)
        return np.stack([self._ref.scores(q, e) for q, e in zip(queries.query_id, embs)])

    def _finetuned(self, queries):
        from src.task1.finetune import finetuned_embeddings
        from src.task1.rank import query_texts
        mode, rw = "rewrite+title_query", self.cfg.get("rewrite_tag")
        # Always the same train + test pieces, so both splits share one cached fine-tuning run.
        pieces = {s: query_texts(data.load_queries(s), mode, rw) for s in ("train", "test")}
        ft_cfg = {k: v for k, v in self.cfg.get("finetune", {}).items() if k != "beta"}
        embs = finetuned_embeddings(self.index, pieces, data.load_qrels(), ft_cfg)
        split = "train" if set(queries.query_id) <= set(pieces["train"]) else "test"
        return np.stack([self.index.clip_scores(embs[split][q]) for q in queries.query_id])

    def _adapter(self, queries, tag=None):
        from src.task1.adapter import adapted_vectors
        tag = tag or self.audio_tag
        index = self._index(tag)
        train = data.load_queries("train")
        mode = "rewrite+title_query"
        ids = {"train": train.query_id.tolist(), "other": queries.query_id.tolist()}
        embs = {"train": self._clap_queries(train, mode, tag), "other": self._clap_queries(queries, mode, tag)}
        vecs = adapted_vectors(index, embs, ids, data.load_qrels(),
                               self.cfg.get("adapter", {}).get("lam", 10.0))
        if set(ids["other"]) <= set(ids["train"]):  # train queries: use the out-of-fold vectors
            row = {q: i for i, q in enumerate(ids["train"])}
            v = vecs["train"][[row[q] for q in ids["other"]]]
        else:
            v = vecs["other"]
        return np.stack([index.clip_scores(x[None]) for x in v])

    # --- public --------------------------------------------------------------------

    def build(self, queries, names):
        """{name: (len(queries), n_clips)} for the requested feature names."""
        out = {}
        for name in names:
            base, _, tag = name.partition("@")
            if tag:
                modes = {"clap_title_query": "title_query", "clap_rewrite_tq": "rewrite+title_query",
                         "clap_rewrite": "rewrite"}
                if base == "adapter":
                    out[name] = self._adapter(queries, tag)
                elif base in modes:
                    out[name] = self._clap(queries, modes[base], tag)
                else:
                    raise ValueError(f"@<audio_tag> works only with adapter and {sorted(modes)}, not {base}")
            elif name == "clap_title_query":
                out[name] = self._clap(queries, "title_query")
            elif name == "clap_rewrite_tq":
                out[name] = self._clap(queries, "rewrite+title_query")
            elif name.partition(":")[0] in ("cap_post", "cap_rewrite", "qcap_post", "qcap_rewrite"):
                from src.task1.caption_index import DEFAULT_EMBEDDER, QWEN3_EMBEDDER
                kind, _, ctag = name.partition(":")
                emb = QWEN3_EMBEDDER if kind.startswith("q") else DEFAULT_EMBEDDER
                q = self._bge_queries(queries, "post" if kind.endswith("post") else "rewrite", emb)
                out[name] = q @ self._caption_docs(ctag or None, emb).T
            elif name in ("d2q_max", "d2q_mean"):
                mx, mean = self._d2q_scores(queries)
                out[name] = mx if name == "d2q_max" else mean
            elif name == "ref":
                out[name] = self._reference(queries)
            elif name == "feedback":
                k = self.cfg.get("feedback", {}).get("k", 5)
                embs = self._clap_queries(queries, "rewrite+title_query")
                out[name] = np.stack([self.index.feedback_scores(embs[q], self.index.clip_scores(embs[q]), k)
                                      for q in queries.query_id])
            elif name == "clap_finetuned":
                out[name] = self._finetuned(queries)
            elif name == "adapter":
                out[name] = self._adapter(queries)
            elif name == "clip_prior":
                out[name] = clip_prior(queries.query_id, data.load_qrels(), self.clip_ids)
            elif name == "log_duration":
                dur = np.log1p(self.corpus.duration_s.to_numpy())
                out[name] = np.tile(dur, (len(queries), 1))
            else:
                raise ValueError(f"unknown feature: {name}")
        return out


def clip_prior(query_ids, qrels, clip_ids):
    """(n_queries, n_clips) log(1 + count of other train queries that found the clip relevant).

    Some clips answer many requests (321 clips are relevant for 2+ train queries). A query's
    own judgments are left out, so a train query is scored as if its labels were unknown;
    test queries are not in qrels, so they see all train counts.
    """
    pos = {s: i for i, s in enumerate(clip_ids)}
    total = np.zeros(len(clip_ids))
    for judged in qrels.values():
        for s, rel in judged.items():
            if rel > 0:
                total[pos[s]] += 1
    out = np.tile(total, (len(query_ids), 1))
    for qi, q in enumerate(query_ids):
        for s, rel in qrels.get(q, {}).items():
            if rel > 0:
                out[qi, pos[s]] -= 1
    return np.log1p(out)
