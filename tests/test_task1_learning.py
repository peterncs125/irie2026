"""Checks for the learned fusion (ltr.py), caption segmenting and the fusion pipeline."""
import numpy as np
import pytest

from src.task1.learning import ltr
from src.task1.experts.caption_audio import segment_starts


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
    from src.task1 import data
    from src.task1.learning import features
    from src.task1 import pipeline
    from src.common.eval import evaluate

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


class TestAdapter:
    def setup_method(self):
        from src.task1.learning import adapter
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
    from src.task1.learning.adapter import targets
    from src.task1.experts.rank import ClipIndex
    # Clip "a" has a window matching the query (x) and one that does not (y); "b" is along z.
    index = ClipIndex({"a": np.array([[1.0, 0, 0], [0, 1.0, 0]]), "b": np.array([[0, 0, 1.0]])})
    Q = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    qrels = {"q1": {"a": 2, "b": 1}, "q2": {"b": 0}}
    T = targets(Q, ["q1", "q2"], qrels, index)
    assert T[0] == pytest.approx(np.array([2, 0, 1]) / np.sqrt(5))  # a's x-window x2, plus b
    assert not T[1].any()  # no relevant clips -> zero target


def test_feature_names_route_to_the_right_expert(monkeypatch):
    """Each feature name calls the expert it names, with the right model and query text."""
    import pandas as pd
    from src.task1.learning.features import FeatureBuilder

    fb = FeatureBuilder({"features": [], "rewrite_tag": "rw"})
    n = len(fb.clip_ids)
    calls = []

    def fake_audio(queries, mode, tag):
        calls.append(("audio", mode, tag))
        return np.zeros((len(queries), n))

    def fake_adapter(queries, tag):
        calls.append(("adapter", tag))
        return np.zeros((len(queries), n))

    monkeypatch.setattr(fb, "_audio", fake_audio)
    monkeypatch.setattr(fb, "_adapter", fake_adapter)
    monkeypatch.setattr(fb, "_text_queries", lambda q, kind: calls.append(("text", kind)) or np.zeros((len(q), 3)))
    monkeypatch.setattr(fb, "_caption_docs", lambda tag: calls.append(("captions", tag)) or np.zeros((n, 3)))

    queries = pd.DataFrame({"query_id": ["q1"], "title": ["t"], "query": ["p"]})
    names = ["audio_rewrite@m1", "audio_rewrite_post@m2", "audio_post@m1", "adapter@m3",
             "caption_post:c1", "caption_rewrite:c2", "log_duration"]
    out = fb.build(queries, names)
    assert list(out) == names and all(v.shape == (1, n) for v in out.values())
    assert calls == [("audio", "rewrite", "m1"), ("audio", "rewrite+title_query", "m2"),
                     ("audio", "title_query", "m1"), ("adapter", "m3"),
                     ("text", "post"), ("captions", "c1"), ("text", "rewrite"), ("captions", "c2")]


@pytest.mark.parametrize("name", ["audio_rewrite", "adapter", "caption_post", "clap_title_query"],
                         ids=["audio_without_model", "adapter_without_model", "caption_without_captioner", "old_name"])
def test_incomplete_or_old_feature_names_fail(name):
    import pandas as pd
    from src.task1.learning.features import FeatureBuilder
    with pytest.raises(ValueError, match="unknown feature"):
        FeatureBuilder({"features": []}).build(pd.DataFrame({"query_id": ["q"], "title": ["t"], "query": ["p"]}), [name])


def test_ablation_variants():
    import yaml
    from src.task1.analysis.ablations import variants
    cfg = yaml.safe_load(open("configs/audio_final.yaml"))
    v = {name: c["features"] for name, (_, _, c) in variants(cfg).items()}
    full = v["full"]
    assert full == cfg["features"]
    # No rewrite: every audio score reads the post, rewrite caption scores are gone, nothing else changes.
    assert not any("rewrite" in f for f in v["no_rewrite"])
    assert {f for f in v["no_rewrite"] if f.startswith("audio_post@")} == \
        {f"audio_post@{t}" for t in ("clap_fusion_w10", "clap_msa_w10", "peav_large_w30")}
    assert variants(cfg)["no_rewrite"][2]["adapter"]["text_mode"] == "title_query"
    assert set(v["only_clap"]) == {f for f in full if f.endswith("@clap_fusion_w10")} | {"log_duration"}
    assert not any(f.endswith("@peav_large_w30") for f in v["without_peav_large_w30"])
    assert len(v["without_peav_large_w30"]) == len(full) - 3
    assert not any(f.startswith("adapter@") for f in v["without_adapters"])
    assert cfg["features"] == full  # building variants must not change the config itself
