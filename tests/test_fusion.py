"""Checks for the learned fusion (ltr.py), caption segmenting and the fusion pipeline."""
import numpy as np
import pytest

from src.task1 import ltr
from src.task1.caption_audio import segment_starts


class TestSegmentStarts:
    @pytest.mark.parametrize("dur, expected", [(5, [0.0]), (30, [0.0]), (45, [0.0, 15.0]),
                                               (100, [0.0, 35.0, 70.0])],
                             ids=["short", "exactly_30", "two_segments", "capped_at_three"])
    def test_segments(self, dur, expected):
        assert segment_starts(dur) == expected


def test_zscore_rows_standardises_each_query():
    z = ltr.zscore_rows(np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 40.0]]))
    assert z.mean(axis=1) == pytest.approx([0, 0], abs=1e-9)
    assert z.std(axis=1) == pytest.approx([1, 1], abs=1e-6)


def test_training_rows_labels_and_weights():
    X = np.arange(2 * 4 * 1, dtype=float).reshape(2, 4, 1)
    qrels = {"q1": {"c0": 2, "c1": 0}, "q2": {"c3": 1}}
    pos = {f"c{i}": i for i in range(4)}
    rows, ys, ws = ltr.training_rows(X, ["q1", "q2"], qrels, pos, n_neg=1, rng=np.random.default_rng(0))
    # q1: c0 (pos, w2), c1 (judged neg), 1 random unjudged; q2: c3 (pos, w1), 1 random unjudged
    assert ys.tolist() == [1, 0, 0, 1, 0]
    assert ws.tolist() == [2.0, 1.0, 1.0, 1.0, 1.0]
    assert rows[2, 0] in (X[0, 2, 0], X[0, 3, 0])  # unjudged negative is never c0 or c1


def test_out_of_fold_learns_informative_feature():
    # Feature 0 marks the relevant clip, feature 1 is noise: OOF scores must rank it first.
    rng = np.random.default_rng(0)
    nq, nc = 20, 30
    qids = [f"q{i}" for i in range(nq)]
    pos = {f"c{i}": i for i in range(nc)}
    target = rng.integers(0, nc, nq)
    X = rng.normal(size=(nq, nc, 2))
    X[np.arange(nq), target, 0] += 5
    qrels = {q: {f"c{t}": 2} for q, t in zip(qids, target)}
    scores = ltr.out_of_fold_scores(X, qids, qrels, pos, n_folds=5, n_neg=5)
    assert (scores.argmax(axis=1) == target).mean() > 0.9


def test_fusion_pipeline_end_to_end(monkeypatch):
    """run_fusion on real query/qrels files with fake features: one leaks the train labels.

    The leaking feature only exists so the wiring can be checked (train scores high, test
    rankings complete); it says nothing about real performance.
    """
    from src.task1 import data, features, pipeline
    from src.eval import evaluate

    clip_ids = data.load_corpus().sound_id.tolist()
    qrels = data.load_qrels()

    class FakeBuilder:
        def __init__(self, cfg):
            self.clip_ids = clip_ids

        def build(self, queries, names):
            rng = np.random.default_rng(0)
            leak = np.zeros((len(queries), len(clip_ids)))
            for qi, q in enumerate(queries.query_id):
                for sid, rel in qrels.get(q, {}).items():
                    leak[qi, clip_ids.index(sid)] = rel
            return {"leak": leak, "noise": rng.normal(size=leak.shape)}

    monkeypatch.setattr(features, "FeatureBuilder", FakeBuilder)
    out = pipeline.run({"method": "fusion", "features": ["leak", "noise"]})
    assert len(out["test"]) == 200 and all(len(v) == 10 for v in out["test"].values())
    mean, _ = evaluate(out["train"], qrels, "ndcg@10")
    assert mean > 0.9


def test_max_and_mean_per_clip():
    from src.task1.caption_index import max_and_mean_per_clip
    # Clip 0 owns texts 0-1, clip 1 owns text 2.
    sims = np.array([[0.2, 0.8, 0.5]])
    mx, mean = max_and_mean_per_clip(sims, np.array([0, 0, 1]))
    assert mx == pytest.approx(np.array([[0.8, 0.5]]))
    assert mean == pytest.approx(np.array([[0.5, 0.5]]))


def test_clip_prior_leaves_out_own_labels():
    from src.task1.features import clip_prior
    qrels = {"q1": {"a": 2, "b": 0}, "q2": {"a": 1}}
    prior = clip_prior(["q1", "q2", "test_q"], qrels, ["a", "b"])
    # q1 and q2 each see only the other query's vote for "a"; a test query sees both.
    assert np.exp(prior) - 1 == pytest.approx(np.array([[1, 0], [1, 0], [2, 0]]))


def test_feedback_pulls_in_clips_that_sound_like_the_top_result():
    from src.task1.rank import ClipIndex
    # "a" matches the text best; "c" sounds like "a"'s best window; "b" matches neither.
    s = 1 / np.sqrt(2)
    index = ClipIndex({"a": np.array([[1.0, 0.0, 0.0]]), "b": np.array([[0.0, 1.0, 0.0]]),
                       "c": np.array([[s, 0.0, s]])})
    query = np.array([[1.0, 0.0, 0.0]])
    fb = index.feedback_scores(query, index.clip_scores(query), k=1)
    assert fb == pytest.approx([1.0, 0.0, s])


class TestAdapter:
    def setup_method(self):
        from src.task1 import adapter
        self.a = adapter
        rng = np.random.default_rng(0)
        # Text vectors Q; their "true" audio targets are a fixed rotation of them, so a
        # linear map can learn the mapping from other queries.
        self.Q = self.a._normalise(rng.normal(size=(200, 8)))
        R, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        self.T = self.a._normalise(self.Q @ R)

    def test_large_lambda_changes_nothing(self):
        W = self.a.fit(self.Q, self.T, lam=1e9)
        assert self.a.adapt(self.Q, W) == pytest.approx(self.Q, abs=1e-6)

    def test_out_of_fold_moves_queries_towards_their_targets(self):
        before = np.sum(self.Q * self.T, axis=1).mean()
        after = np.sum(self.a.out_of_fold(self.Q, self.T, lam=1.0) * self.T, axis=1).mean()
        assert after > before + 0.3

    def test_queries_without_positives_do_not_affect_fit(self):
        T = self.T.copy()
        T[:50] = 0  # no relevant clips: must be ignored, not pull W towards zero
        W = self.a.fit(self.Q, T, lam=1.0)
        assert np.sum(self.a.adapt(self.Q[:50], W) * self.T[:50], axis=1).mean() > 0.8


def test_adapter_targets_use_best_matching_window_weighted_by_relevance():
    from src.task1.adapter import targets
    from src.task1.rank import ClipIndex
    # Clip "a" has a window matching the query (x) and one that does not (y); "b" is along z.
    index = ClipIndex({"a": np.array([[1.0, 0, 0], [0, 1.0, 0]]), "b": np.array([[0, 0, 1.0]])})
    Q = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    qrels = {"q1": {"a": 2, "b": 1}, "q2": {"b": 0}}
    T = targets(Q, ["q1", "q2"], qrels, index)
    assert T[0] == pytest.approx(np.array([2, 0, 1]) / np.sqrt(5))  # a's x-window x2, plus b
    assert not T[1].any()  # no relevant clips -> zero target


@pytest.mark.parametrize("best_window, duration, expected",
                         [(0, 5, 0.0), (0, 100, 0.0), (5, 100, 40.0), (9, 95, 65.0)],
                         ids=["short_clip", "best_at_start", "centred", "clamped_to_end"])
def test_listen_offset(best_window, duration, expected):
    from src.task1.audio_rerank import listen_offset
    assert listen_offset(best_window, duration) == expected


def test_audio_rerank_wiring(monkeypatch):
    """With weight 1, the final top-10 is the top_n reordered purely by the (fake) LLM."""
    import pandas as pd
    from src.task1 import audio_rerank, pipeline
    from src.task1.rank import ClipIndex

    ids = [f"c{i}" for i in range(30)]
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(30, 4))

    class FakeBuilder:
        clip_ids = ids
        corpus = pd.DataFrame({"sound_id": ids, "duration_s": np.full(30, 12.0)})
        index = ClipIndex({s: v[None] / np.linalg.norm(v) for s, v in zip(ids, vecs)})

        def _clap_queries(self, queries, mode):
            return {q: np.ones((1, 4)) for q in queries.query_id}

    class FakeReranker:
        def score(self, pairs):  # prefers clips with a higher number in their id
            return {(q, s): float(s[1:]) for q, s, *_ in pairs}

    monkeypatch.setattr(audio_rerank, "AudioReranker", FakeReranker)
    queries = {s: pd.DataFrame({"query_id": ["q"], "title": ["t"], "query": ["p"]}) for s in pipeline.SPLITS}
    first = {s: np.arange(30, dtype=float)[::-1][None] for s in pipeline.SPLITS}  # c0 best ... c29 worst
    out = pipeline._audio_rerank({"top_n": 12, "weight": 1.0}, FakeBuilder(), queries, first)
    # Top 12 by fusion are c0..c11; the fake LLM reverses them.
    assert out["train"]["q"] == [f"c{i}" for i in range(11, 1, -1)]
