import numpy as np
import pytest

from scripts.ensemble_ablation import contrast, holm, metrics
from src.task1.analysis.hit_count import edits


def test_holdout_average_before_ranking():
    # The relevant clip is second under both rankers but first after averaging.
    a = np.array([[2.,3.,0.]])
    b = np.array([[2.,0.,3.]])
    f = lambda x: metrics(["q"],["a","b","c"],{"q":{"a":1}}, x)[0]
    assert f((a+b)/2) == 1.0
    assert f(a) == f(b) < 1.0


def test_paired_gain_direction():
    r=contrast(np.array([.5,.3,.8]), np.array([.1,.8,.8]))
    assert (r["win"],r["tie"],r["loss"]) == (1,1,1)
    assert r["mean_win"] == .5 and r["mean_loss"] == -.4
    assert r["gain"] == pytest.approx(.1/3)


def test_adjusted_p_values():
    np.testing.assert_allclose(holm([.4,.02,.01,.03]), [.4,.06,.04,.06])


def test_count_edits_change_only_phrase():
    assert edits("7b","A, three distinct hits, B.") == [
        "A, B.", "A, distinct hits, B.", "A, two distinct hits, B.", "A, three distinct hits, B."]
    assert edits("lab","A.") == [
        "A.", "A, distinct hits.", "A, two distinct hits.", "A, three distinct hits."]


@pytest.fixture
def study(tmp_path, monkeypatch):
    from src.task1.analysis import contest

    monkeypatch.setattr(contest, "WORK", tmp_path / "study/mechanisms")
    monkeypatch.setattr(contest, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(contest.rewrite, "cache_path", lambda tag: contest.CACHE / f"{tag}.json")
    return contest


@pytest.mark.parametrize("model", ["7b", "lab", "dense", "glimmer"])
def test_training_rewrites_isolate_new_text(study, model):
    lines = ["a sound"]
    if model in ("7b", "lab"):
        source = study.WORK.parent / f"{model}.json"
        study.save(source, {"q": {"captions": lines}})
    else:
        source = study.WORK / f"{model}_full.json"
        study.save(source, {"q": lines})
    shared = study.TAGS[model]
    tag, rows = study.training_rewrites(model, ["q"])
    assert tag != shared
    assert study.rewrite.load_rewrites(tag) == rows == {"q": lines}
    original = {"q": ["other sound"], "test": ["test sound"]}
    study.save(study.rewrite.cache_path(shared), original)
    assert study.training_rewrites(model, ["q"]) == (tag, rows)
    assert study.rewrite.load_rewrites(shared) == original
    with pytest.raises(ValueError, match="missing_id"):
        study.training_rewrites(model, ["missing_id"])
    study.save(source, {"q": [" "]})
    with pytest.raises(ValueError, match="invalid"):
        study.training_rewrites(model, ["q"])


def test_train_only_keeps_test_vectors(study, monkeypatch):
    import pickle
    from types import SimpleNamespace

    from src.task1.experts import audio_models

    def queries(split):
        assert split == "train"
        return study.pd.DataFrame([dict(query_id="q", title="song", query="a tune")])

    monkeypatch.setattr(study.data, "load_queries", queries)
    encoder = SimpleNamespace(embed_text=lambda texts: np.ones((len(texts), 2)))
    monkeypatch.setattr(audio_models, "load_audio_model", lambda tag: encoder)
    tag = study.TAGS["lab"]
    study.save(study.rewrite.cache_path(tag), {"q": ["piano"], "test": ["other"]})
    path = study.CACHE / "text" / f"audio_rewrite_{tag}.pkl"
    path.parent.mkdir()
    path.write_bytes(pickle.dumps({"test": np.zeros((1, 2))}))
    study.precompute("audio", ["lab"], train_only=True)
    rows = pickle.loads(path.read_bytes())
    np.testing.assert_array_equal(rows["test"], np.zeros((1, 2)))
    np.testing.assert_array_equal(rows["q"], np.ones((1, 2)))
