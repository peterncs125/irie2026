"""Hand-computed checks for the metrics and loaders in src/common/eval.py."""
import math

import pytest

from src.common.eval import evaluate, load_audio_qrels, load_video_answers, mrr_at_10, ndcg_at_10


def dcg(rels):
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


# "a" is the 11th raw entry but the 10th distinct id, so it must still count.
DUP_PUSHES_INTO_TOP10 = ["x0", "x0"] + [f"x{i}" for i in range(1, 9)] + ["a"]


class TestNdcg:
    def test_ideal_order_is_one(self):
        assert ndcg_at_10(["a", "b", "c"], {"a": 2, "b": 1, "c": 0}) == pytest.approx(1.0)

    def test_swapped_order_matches_hand_computation(self):
        # Ranking b, a: DCG = 1/log2(2) + 2/log2(3) = 2.26186
        # Ideal a, b:   DCG = 2/log2(2) + 1/log2(3) = 2.63093
        assert ndcg_at_10(["b", "a"], {"a": 2, "b": 1}) == pytest.approx(dcg([1, 2]) / dcg([2, 1]))

    def test_unjudged_ids_count_as_zero(self):
        # "x" is unjudged, pushes "a" to rank 2: DCG = 2/log2(3); ideal = 2
        assert ndcg_at_10(["x", "a"], {"a": 2}) == pytest.approx((2 / math.log2(3)) / 2)

    def test_duplicates_count_once(self):
        # The second "a" is dropped, so "b" sits at rank 2, giving the ideal ordering.
        assert ndcg_at_10(["a", "a", "b"], {"a": 2, "b": 1}) == pytest.approx(1.0)

    def test_dedupe_happens_before_top10_cut(self):
        assert ndcg_at_10(DUP_PUSHES_INTO_TOP10, {"a": 2}) == pytest.approx(1 / math.log2(11))

    def test_only_top_10_counts(self):
        ranking = [f"x{i}" for i in range(10)] + ["a"]  # "a" at rank 11
        assert ndcg_at_10(ranking, {"a": 2}) == 0.0

    def test_idcg_uses_top_10_judged_only(self):
        # 12 relevant judged clips; a perfect top 10 should still score 1.
        rels = {f"r{i}": 1 for i in range(12)}
        assert ndcg_at_10([f"r{i}" for i in range(10)], rels) == pytest.approx(1.0)

    def test_partial_credit_for_grade_one(self):
        # Grade-2 clip not retrieved, grade-1 clip at rank 1: DCG = 1, IDCG = 2 + 1/log2(3)
        assert ndcg_at_10(["b"], {"a": 2, "b": 1}) == pytest.approx(1 / dcg([2, 1]))

    @pytest.mark.parametrize(
        "ranking, rels",
        [(["a"], {"a": 0}), (["a"], {}), ([], {"a": 2})],
        ids=["all_judged_zero", "no_judgments", "empty_ranking"],
    )
    def test_zero_cases(self, ranking, rels):
        assert ndcg_at_10(ranking, rels) == 0.0


class TestMrr:
    @pytest.mark.parametrize(
        "ranking, expected",
        [
            (["a", "b"], 1.0),
            (["b", "a"], 0.5),
            (["b", "c", "a"], 1 / 3),
            ([f"x{i}" for i in range(10)] + ["a"], 0.0),
            (["b", "b", "a"], 0.5),
            (DUP_PUSHES_INTO_TOP10, 0.1),
            ([], 0.0),
        ],
        ids=["rank1", "rank2", "rank3", "rank11_cut", "duplicate_dropped",
             "dedupe_before_cut", "empty"],
    )
    def test_mrr(self, ranking, expected):
        assert mrr_at_10(ranking, "a") == pytest.approx(expected)


class TestEvaluate:
    def test_missing_query_scores_zero_mrr(self):
        mean, per_query = evaluate({"q1": ["a"]}, {"q1": "a", "q2": "b"}, "mrr@10")
        assert per_query == {"q1": 1.0, "q2": 0.0}
        assert mean == pytest.approx(0.5)

    def test_missing_query_scores_zero_ndcg(self):
        mean, per_query = evaluate({"q1": ["a"]}, {"q1": {"a": 2}, "q2": {"b": 1}}, "ndcg@10")
        assert per_query == {"q1": pytest.approx(1.0), "q2": 0.0}
        assert mean == pytest.approx(0.5)

    def test_ignores_unlabelled_rankings(self):
        mean, per_query = evaluate({"q1": ["a"], "extra": ["z"]}, {"q1": "a"}, "mrr@10")
        assert set(per_query) == {"q1"}
        assert mean == 1.0

    def test_empty_labels(self):
        assert evaluate({}, {}, "mrr@10") == (0.0, {})

    def test_unknown_metric_raises(self):
        with pytest.raises(ValueError):
            evaluate({}, {"q1": "a"}, "map")


class TestLoaders:
    def test_load_audio_qrels(self, tmp_path):
        path = tmp_path / "qrels.csv"
        path.write_text("query_id,sound_id,relevance\nq1,s1,2\nq1,s2,0\nq2,s1,1\n")
        qrels = load_audio_qrels(path)
        assert qrels == {"q1": {"s1": 2, "s2": 0}, "q2": {"s1": 1}}
        assert type(qrels["q1"]["s1"]) is int

    def test_load_video_answers_skips_blank_lines(self, tmp_path):
        path = tmp_path / "q.jsonl"
        path.write_text('{"query_id": "q1", "query": "x", "answer": "v1"}\n\n'
                        '{"query_id": "q2", "query": "y", "answer": "v2"}\n')
        assert load_video_answers(path) == {"q1": "v1", "q2": "v2"}
