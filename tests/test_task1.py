"""Checks for Task 1 clip scoring and query splitting (no model needed)."""
import numpy as np
import pytest

from src.task1.rank import ClipIndex
from src.task1.reference import ReferenceScorer, clip_vectors, fuse
from src.task1.rewrite import parse_captions
from src.task1.text import query_pieces

# Two clips in a 2-D embedding space: "a" has windows along x and y, "b" one window along y.
WINDOWS = {"a": np.array([[1.0, 0.0], [0.0, 1.0]]), "b": np.array([[0.0, 1.0]])}


class TestClipIndex:
    def test_window_max_takes_best_window(self):
        scores = ClipIndex(WINDOWS).clip_scores(np.array([[1.0, 0.0]]), window_agg="max")
        assert scores == pytest.approx([1.0, 0.0])

    def test_window_mean_averages_windows(self):
        scores = ClipIndex(WINDOWS).clip_scores(np.array([[1.0, 0.0]]), window_agg="mean")
        assert scores == pytest.approx([0.5, 0.0])

    @pytest.mark.parametrize("piece_agg, expected", [("mean", [1.0, 0.5]), ("max", [1.0, 1.0])],
                             ids=["mean", "max"])
    def test_piece_aggregation(self, piece_agg, expected):
        pieces = np.array([[1.0, 0.0], [0.0, 1.0]])
        scores = ClipIndex(WINDOWS).clip_scores(pieces, window_agg="max", piece_agg=piece_agg)
        assert scores == pytest.approx(expected)

    def test_top_k_orders_by_score(self):
        index = ClipIndex(WINDOWS)
        assert index.top_k(np.array([0.1, 0.9])) == ["b", "a"]


class TestQueryPieces:
    def test_title_mode(self):
        assert query_pieces(" Tin  Roof ", "body", "title") == ["Tin Roof"]

    def test_title_query_strips_urls(self):
        assert query_pieces("Rain", "see http://x.com/a now", "title_query") == ["Rain. see now"]

    def test_chunks_split_sentences_and_lines_and_drop_short(self):
        body = "Rain on a tin roof. Thanks!\n\n1. Water pouring into dirt."
        assert query_pieces("Tin Roof", body, "chunks") == [
            "Tin Roof", "Rain on a tin roof.", "Water pouring into dirt."]

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            query_pieces("t", "q", "nope")


class TestRewriteModes:
    def test_rewrite_mode_returns_captions(self):
        assert query_pieces("t", "q", "rewrite", ["a dog barks"]) == ["a dog barks"]

    def test_rewrite_plus_title_query_appends_original(self):
        assert query_pieces("Dog", "barking", "rewrite+title_query", ["a dog barks"]) == [
            "a dog barks", "Dog. barking"]


class TestParseCaptions:
    def test_strips_list_markers_and_quotes(self):
        text = '1. "a door creaks open"\n- rain on a tin roof\n\n* wind howling'
        assert parse_captions(text) == ["a door creaks open", "rain on a tin roof", "wind howling"]

    def test_keeps_at_most_three(self):
        assert len(parse_captions("a\nb\nc\nd")) == 3

    def test_empty_output(self):
        assert parse_captions("  \n ") == []


class TestReferenceScorer:
    # Clip vectors: c0 along x, c1 along y. Train query "t1" (text along x) judged c0 relevant;
    # "t2" (text along y) judged c1 relevant.
    CLIPS = np.array([[1.0, 0.0], [0.0, 1.0]])
    TRAIN = np.array([[1.0, 0.0], [0.0, 1.0]])
    QRELS = {"t1": {"c0": 2}, "t2": {"c1": 2, "c0": 0}}

    def scorer(self, k):
        return ReferenceScorer(["t1", "t2"], self.TRAIN, self.QRELS, ["c0", "c1"], self.CLIPS, k)

    def test_nearest_train_query_supplies_reference(self):
        # A new query close to t1 borrows t1's relevant clip c0.
        scores = self.scorer(k=1).scores("new", np.array([0.9, 0.1]))
        assert scores == pytest.approx([1.0, 0.0])

    def test_query_never_uses_its_own_labels(self):
        # Query t1 is closest to its own train entry; it must skip it and use t2, whose
        # relevant clip is c1 (t2 needs a positive similarity to get non-zero weight).
        scores = self.scorer(k=1).scores("t1", np.array([0.9, 0.1]))
        assert scores == pytest.approx([0.0, 1.0])

    def test_irrelevant_judgments_are_not_references(self):
        # t2's c0 has relevance 0, so it must not pull the centroid towards c0.
        scores = self.scorer(k=1).scores("new", np.array([0.0, 1.0]))
        assert scores == pytest.approx([0.0, 1.0])

    def test_no_positive_neighbours_gives_zero_scores(self):
        scores = self.scorer(k=1).scores("new", np.array([-1.0, 0.0]))
        assert not scores.any()


class TestFuse:
    def test_alpha_one_keeps_text_ranking(self):
        text, ref = np.array([3.0, 1.0, 2.0]), np.array([0.0, 5.0, 1.0])
        assert np.argsort(-fuse(text, ref, 1.0)).tolist() == [0, 2, 1]

    def test_alpha_zero_follows_reference(self):
        text, ref = np.array([3.0, 1.0, 2.0]), np.array([0.0, 5.0, 1.0])
        assert np.argsort(-fuse(text, ref, 0.0)).tolist() == [1, 2, 0]

    def test_all_zero_reference_returns_text_scores(self):
        text = np.array([3.0, 1.0])
        assert fuse(text, np.zeros(2), 0.5) is text


def test_clip_vectors_are_normalised_window_means():
    index = ClipIndex({"a": np.array([[1.0, 0.0], [0.0, 1.0]]), "b": np.array([[0.0, 2.0]])})
    s = 1 / np.sqrt(2)
    assert clip_vectors(index) == pytest.approx(np.array([[s, s], [0.0, 1.0]]))
