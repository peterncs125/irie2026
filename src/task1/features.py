"""Per-(query, clip) scores ("features") that the learned fusion combines.

Every feature is a (n_queries, n_clips) array. Names say which expert produces the score:

    audio_rewrite@<audio_tag>       audio-text model: LLM rewrite vs the clip's best window
    audio_rewrite_post@<audio_tag>  same with the rewrite and the post as two text pieces
    audio_post@<audio_tag>          same with the post only (title + body; used in ablations)
    adapter@<audio_tag>             same model, query moved by the learned adapter (adapter.py),
                                    out-of-fold for train queries
    caption_post:<caption_tag>      bge-m3: whole post vs the clip's captions from that captioner
    caption_rewrite:<caption_tag>   bge-m3: LLM rewrite vs those captions
    reference                       clips relevant to similar train queries (reference.py)
    log_duration                    log clip length

Audio tags are listed in audio_models.py, caption tags come from caption_audio.py
(e.g. Qwen2-Audio-7B-Instruct_v1). The LLM rewrite used everywhere is cfg["rewrite_tag"].
"""
import numpy as np

from src.task1 import data

AUDIO_MODES = {"audio_rewrite": "rewrite", "audio_rewrite_post": "rewrite+title_query",
               "audio_post": "title_query"}


class FeatureBuilder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.corpus = data.load_corpus()
        self.clip_ids = self.corpus.sound_id.tolist()
        self._indices, self._cap_docs, self._ref = {}, {}, None

    # --- helpers -----------------------------------------------------------------

    def _index(self, tag):
        """Cached window embeddings of every clip for one audio model."""
        if tag not in self._indices:
            from src.task1.embed_audio import load_window_embeddings
            from src.task1.rank import ClipIndex
            self._indices[tag] = ClipIndex(load_window_embeddings(self.clip_ids, tag))
        return self._indices[tag]

    def _query_embs(self, queries, mode, tag):
        from src.task1.rank import embed_queries
        return embed_queries(queries, mode, tag, self.cfg.get("rewrite_tag"))

    def _audio(self, queries, mode, tag):
        embs, index = self._query_embs(queries, mode, tag), self._index(tag)
        return np.stack([index.clip_scores(embs[q]) for q in queries.query_id])

    def _adapter(self, queries, tag):
        from src.task1.adapter import adapted_vectors
        index, train = self._index(tag), data.load_queries("train")
        # The adapter starts from the same query text as audio_rewrite_post; the ablation
        # without the LLM rewrite sets adapter.text_mode to title_query.
        mode = self.cfg.get("adapter", {}).get("text_mode", "rewrite+title_query")
        ids = {"train": train.query_id.tolist(), "other": queries.query_id.tolist()}
        embs = {"train": self._query_embs(train, mode, tag), "other": self._query_embs(queries, mode, tag)}
        vecs = adapted_vectors(index, embs, ids, data.load_qrels(), self.cfg.get("adapter", {}).get("lam", 10.0))
        if set(ids["other"]) <= set(ids["train"]):  # train queries: use the out-of-fold vectors
            row = {q: i for i, q in enumerate(ids["train"])}
            v = vecs["train"][[row[q] for q in ids["other"]]]
        else:
            v = vecs["other"]
        return np.stack([index.clip_scores(x[None]) for x in v])

    def _text_queries(self, queries, kind):
        """bge-m3 embeddings of the whole post or of the LLM rewrite."""
        from src.task1.caption_index import embed_query_texts, post_text
        if kind == "post":
            return embed_query_texts({r.query_id: post_text(r.title, r.query) for r in queries.itertuples()}, "post")
        from src.task1.rewrite import load_rewrites
        rw = load_rewrites(self.cfg["rewrite_tag"])
        return embed_query_texts({q: " ".join(rw[q]) for q in queries.query_id}, f"rewrite_{self.cfg['rewrite_tag']}")

    def _caption_docs(self, tag):
        if tag not in self._cap_docs:
            from src.task1.caption_audio import load_captions
            from src.task1.caption_index import embed_clip_docs
            self._cap_docs[tag] = embed_clip_docs(load_captions(self.clip_ids, tag), tag)
        return self._cap_docs[tag]

    def _reference(self, queries):
        from src.task1.reference import ReferenceScorer, clip_vectors
        if self._ref is None:
            # Clips are compared by their audio in one fixed model (default: the main CLAP), so
            # the score does not change when an ablation removes other audio models.
            tag = self.cfg.get("reference", {}).get("audio_tag", "clap_fusion_w10")
            train = data.load_queries("train")
            self._ref = ReferenceScorer(train.query_id, self._text_queries(train, "post"), data.load_qrels(),
                                        self.clip_ids, clip_vectors(self._index(tag)),
                                        self.cfg.get("reference", {}).get("k", 5))
        embs = self._text_queries(queries, "post")  # queries compared with bge-m3 on the whole post
        return np.stack([self._ref.scores(q, e) for q, e in zip(queries.query_id, embs)])

    # --- public --------------------------------------------------------------------

    def build(self, queries, names):
        """{name: (len(queries), n_clips)} for the requested feature names."""
        out = {}
        for name in names:
            base, _, audio_tag = name.partition("@")
            kind, _, caption_tag = name.partition(":")
            if base in AUDIO_MODES and audio_tag:
                out[name] = self._audio(queries, AUDIO_MODES[base], audio_tag)
            elif base == "adapter" and audio_tag:
                out[name] = self._adapter(queries, audio_tag)
            elif kind in ("caption_post", "caption_rewrite") and caption_tag:
                q = self._text_queries(queries, "post" if kind == "caption_post" else "rewrite")
                out[name] = q @ self._caption_docs(caption_tag).T
            elif name == "reference":
                out[name] = self._reference(queries)
            elif name == "log_duration":
                out[name] = np.tile(np.log1p(self.corpus.duration_s.to_numpy()), (len(queries), 1))
            else:
                raise ValueError(f"unknown feature {name!r}; see the list at the top of features.py")
        return out
