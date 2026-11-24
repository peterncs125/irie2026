"""Checks for Task 1 clip scoring and query splitting (no model needed)."""
import numpy as np
import pytest

from src.task1.rank import ClipIndex
from src.task1.reference import ReferenceScorer, clip_vectors
from src.task1.rewrite import parse_captions
from src.task1.text import query_pieces

# Two clips in a 2-D embedding space: "a" has windows along x and y, "b" one window along y.
WINDOWS = {"a": np.array([[1.0, 0.0], [0.0, 1.0]]), "b": np.array([[0.0, 1.0]])}


class TestClipIndex:
    def test_clip_score_is_best_window(self):
        scores = ClipIndex(WINDOWS).clip_scores(np.array([[1.0, 0.0]]))
        assert scores == pytest.approx([1.0, 0.0])

    def test_text_pieces_are_averaged(self):
        pieces = np.array([[1.0, 0.0], [0.0, 1.0]])
        assert ClipIndex(WINDOWS).clip_scores(pieces) == pytest.approx([1.0, 0.5])

    def test_top_k_orders_by_score(self):
        index = ClipIndex(WINDOWS)
        assert index.top_k(np.array([0.1, 0.9])) == ["b", "a"]


class TestQueryPieces:
    def test_title_mode(self):
        assert query_pieces(" Tin  Roof ", "body", "title") == ["Tin Roof"]

    def test_title_query_strips_urls(self):
        assert query_pieces("Rain", "see http://x.com/a now", "title_query") == ["Rain. see now"]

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


def test_clip_vectors_are_normalised_window_means():
    index = ClipIndex({"a": np.array([[1.0, 0.0], [0.0, 1.0]]), "b": np.array([[0.0, 2.0]])})
    s = 1 / np.sqrt(2)
    assert clip_vectors(index) == pytest.approx(np.array([[s, s], [0.0, 1.0]]))


def test_post_windows_cover_whole_post_within_clap_limit():
    from src.task1 import text
    body = " ".join(f"word{i}" for i in range(200))
    pieces = query_pieces("Title", body, "post_windows")
    assert len(pieces) > 1
    # Every piece fits CLAP's 77 tokens including the 2 start/end markers ...
    assert all(len(text._tokenizer(p)["input_ids"]) <= 77 for p in pieces)
    # ... and together they keep the whole text, in order.
    assert " ".join(pieces).split() == f"Title. {body}".split()
