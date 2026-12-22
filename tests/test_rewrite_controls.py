"""Small synthetic checks for the exploration and the open-weight candidate pipeline."""
from types import SimpleNamespace

import numpy as np
from sklearn.model_selection import KFold

from src.task1.analysis.contest import inner_scores
from src.task1.analysis.controlled_eval import controls, extract
from src.task1.experts.rank import ClipIndex
from src.task1.learning import adapter, ltr


def test_extract_only_uses_source_in_order():
    assert extract("Bell, then bell and drum.", "Drum + bell bell bell BOOM") == "Bell bell drum"
    assert extract("Water tap", "unrelated") == "Water tap"


def test_controls_keep_matching_groups_only():
    runs = controls({"a": "B: beep\nC: beeping\nD: high beep\nE: beeping", "b": "C: alone"})
    assert runs["D"] == {"a": ["high beep"]}
    assert all(list(rows) == ["a"] for rows in runs.values())


def test_nested_adapter_scores_match_direct_ridge():
    rng = np.random.default_rng(1)
    index = ClipIndex({str(i): rng.standard_normal((2, 5)) for i in range(6)})
    ids = [f"q{i}" for i in range(20)]
    embs = {q: rng.standard_normal((1, 5)) for q in ids}
    labels = {q: {str(i % 6): 1} for i, q in enumerate(ids)}
    folds = list(KFold(5, shuffle=True, random_state=0).split(ids))
    builder = SimpleNamespace(cfg={"adapter": {"lam": 10}},
                              _index=lambda tag: index, _query_embs=lambda *args: embs)
    queries = SimpleNamespace(query_id=np.array(ids))
    scores = inner_scores(builder, queries, "audio", labels, folds)
    for (tr, _), actual in zip(folds, scores, strict=True):
        training_ids = [ids[i] for i in tr]
        x = adapter.query_vectors(embs, training_ids)
        t = adapter.targets(x, training_ids, labels, index)
        vectors = adapter.out_of_fold(x, t, 10)
        expected = np.stack([index.clip_scores(row[None]) for row in vectors])
        np.testing.assert_allclose(actual, ltr.zscore_rows(expected), atol=1e-7)
