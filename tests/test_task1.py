"""Checks for Task 1 clip scoring and query splitting (no model needed)."""
import numpy as np
import pytest

from src.task1.experts.rank import ClipIndex
from src.task1.query.rewrite import parse_captions
from src.task1.query.text import query_pieces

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
