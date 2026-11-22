"""Checks for Task 1 clip scoring and query splitting (no model needed)."""
import numpy as np
import pytest

from src.task1.rank import ClipIndex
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
