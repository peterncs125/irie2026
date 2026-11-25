"""Per-(query, clip) scores ("features") that the learned fusion combines.

Every feature is a (n_queries, n_clips) array. Available names:
    clap_title_query   CLAP: title + body text vs best 10 s window
    clap_rewrite_tq    CLAP: LLM captions + title/body pieces vs best window (needs rewrite_tag)
    cap_post           bge-m3: whole post vs the clip's generated captions (needs caption_tag)
    cap_rewrite        bge-m3: LLM rewrite vs the clip's captions (needs rewrite_tag, caption_tag)
    ref                reference audio from similar train queries (see reference.py)
    adapter            CLAP score of the learned adapted query vector (adapter.py;
                       adapter.lam), out-of-fold for train queries
    log_duration       log clip length; lets the model learn a length preference

A CLAP-style score or the adapter can use another audio model by adding "@<audio_tag>", e.g.
clap_rewrite_tq@peav_large_w30 or adapter@clap_msa_w10 (audio tags in audio_models.py); its
embeddings must be cached. "clap_rewrite@<audio_tag>" scores the LLM rewrite alone.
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

    def _caption_docs(self, tag=None):
        from src.task1.caption_index import embed_clip_docs
        tag = tag or self.cfg["caption_tag"]
        if tag not in self._cap_docs:
            from src.task1.caption_audio import load_captions
            self._cap_docs[tag] = embed_clip_docs(load_captions(self.clip_ids, tag), tag)
        return self._cap_docs[tag]

    def _bge_queries(self, queries, kind):
        from src.task1.caption_index import embed_query_texts, post_text
        if kind == "post":
            texts = {r.query_id: post_text(r.title, r.query) for r in queries.itertuples()}
        else:
            from src.task1.rewrite import load_rewrites
            rw = load_rewrites(self.cfg["rewrite_tag"])
            texts = {q: " ".join(rw[q]) for q in queries.query_id}
            kind = f"rewrite_{self.cfg['rewrite_tag']}"
        return embed_query_texts(texts, kind)

    def _reference(self, queries):
        from src.task1.reference import ReferenceScorer, clip_vectors
        ref_cfg = self.cfg.get("reference", {})
        if self._ref is None:
            train = data.load_queries("train")
            self._ref = ReferenceScorer(train.query_id, self._bge_queries(train, "post"), data.load_qrels(),
                                        self.clip_ids, clip_vectors(self.index), ref_cfg.get("k", 5))
        embs = self._bge_queries(queries, "post")  # queries compared with bge-m3 on the whole post
        return np.stack([self._ref.scores(q, e) for q, e in zip(queries.query_id, embs)])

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
            elif name.partition(":")[0] in ("cap_post", "cap_rewrite"):
                kind, _, ctag = name.partition(":")
                q = self._bge_queries(queries, "post" if kind == "cap_post" else "rewrite")
                out[name] = q @ self._caption_docs(ctag or None).T
            elif name == "ref":
                out[name] = self._reference(queries)
            elif name == "adapter":
                out[name] = self._adapter(queries)
            elif name == "log_duration":
                dur = np.log1p(self.corpus.duration_s.to_numpy())
                out[name] = np.tile(dur, (len(queries), 1))
            else:
                raise ValueError(f"unknown feature: {name}")
        return out
