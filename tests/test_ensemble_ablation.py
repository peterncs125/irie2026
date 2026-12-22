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
