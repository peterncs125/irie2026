import numpy as np

from src.task2.fusion import combine, tune_weights, zscore
from src.task2.pipeline import top_k


def test_zscore_standardises_each_row():
    z = zscore(np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 40.0]]))
    np.testing.assert_allclose(z.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=1), 1)


def test_zscore_treats_nan_as_neutral():
    z = zscore(np.array([[1.0, np.nan, 3.0]]))
    np.testing.assert_allclose(z, [[-1.0, 0.0, 1.0]])


def test_zscore_constant_row_is_all_zero():
    np.testing.assert_array_equal(zscore(np.array([[5.0, 5.0]])), [[0.0, 0.0]])


def test_top_k_orders_best_first_and_puts_nan_last():
    ranks = top_k(np.array([[0.1, np.nan, 0.9, 0.5]]), ["a", "b", "c", "d"], ["q"], k=4)
    assert ranks == {"q": ["c", "d", "a", "b"]}


def test_tune_weights_adds_an_expert_that_fixes_the_ranking():
    # Expert "a" ranks v0 first for both queries, narrowly ahead of v3 for q2; expert "b"
    # knows q2's answer is v3 and has no opinion on q1.
    video_ids, query_ids = ["v0", "v1", "v2", "v3"], ["q1", "q2"]
    answers = {"q1": "v0", "q2": "v3"}
    a = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.95]])
    b = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 9.0]])
    z = {"a": zscore(a), "b": zscore(b)}
    weights = tune_weights(z, video_ids, query_ids, answers)
    assert weights["a"] == 1.0 and weights["b"] > 0
    fused = combine(z, weights)
    assert fused[0].argmax() == 0 and fused[1].argmax() == 3


def test_tune_weights_keeps_zero_for_an_expert_that_only_hurts():
    video_ids, query_ids, answers = ["v0", "v1"], ["q1"], {"q1": "v0"}
    good, bad = np.array([[1.0, 0.0]]), np.array([[0.0, 5.0]])
    weights = tune_weights({"good": zscore(good), "bad": zscore(bad)}, video_ids, query_ids, answers)
    assert weights == {"good": 1.0, "bad": 0.0}


def test_answer_ranks_counts_videos_scored_strictly_higher():
    from src.task2.recall import answer_ranks
    scores = np.array([[0.1, 0.9, 0.5], [0.7, 0.2, 0.7]])
    ranks = answer_ranks(scores, ["a", "b", "c"], ["q1", "q2"], {"q1": "c", "q2": "c"})
    assert ranks.tolist() == [2, 1]  # q2: a tie with "a" counts in the answer's favour


def test_rerank_scores_reorders_only_the_top_k():
    from src.task2.rerank import rerank_scores
    video_ids = ["a", "b", "c", "d"]
    fused = np.array([[4.0, 3.0, 2.0, 1.0]])
    # The re-ranker strongly prefers "b" over "a"; "c" and "d" are outside the top 2.
    p_yes = {"q": {"a": 0.1, "b": 0.9}}
    out = rerank_scores(fused, video_ids, ["q"], p_yes, k=2, weight=2.0)
    assert [video_ids[i] for i in np.argsort(-out[0])] == ["b", "a", "c", "d"]


def test_rerank_scores_with_zero_weight_keeps_the_fused_order():
    from src.task2.rerank import rerank_scores
    fused = np.array([[1.0, 3.0, 2.0]])
    out = rerank_scores(fused, ["a", "b", "c"], ["q"], {"q": {"b": 0.1, "c": 0.9}}, k=2, weight=0.0)
    assert np.argsort(-out[0]).tolist() == [1, 2, 0]


def test_ablation_variants_change_one_thing_each():
    from src.task2.ablations import variants
    cfg = {"experts": ["frames", "transcript", "caption"], "rerank": {"top_k": 20}}
    v = variants(cfg)
    assert set(v) == {"full", "no_rerank", "without_frames", "without_transcript", "without_caption", "rerank_only"}
    assert v["without_transcript"][1]["experts"] == ["frames", "caption"]
    assert v["no_rerank"][2] is False and v["full"][2] is True
    assert "weight" in v["rerank_only"][1]["rerank"] and "weight" not in cfg["rerank"]  # original untouched
