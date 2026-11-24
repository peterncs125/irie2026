"""Checks for the paired randomisation test in src/significance.py."""
import numpy as np
import pytest

from src.significance import paired_test


def test_identical_runs_are_not_different():
    a = np.random.default_rng(0).random(100)
    diff, lo, hi, p = paired_test(a, a)
    assert diff == 0 and lo == 0 and hi == 0
    assert p == pytest.approx(1.0)


def test_consistent_improvement_is_significant():
    a = np.random.default_rng(0).random(100)
    diff, lo, hi, p = paired_test(a, a + 0.05)
    assert diff == pytest.approx(0.05)
    assert p < 0.001 and lo > 0


def test_noise_is_not_significant():
    rng = np.random.default_rng(1)
    a = rng.random(279)
    b = a + rng.normal(0, 0.3, 279)  # same expected score, large per-query noise
    _, lo, hi, p = paired_test(a, b - (b - a).mean())  # remove any mean shift exactly
    assert p > 0.5 and lo < 0 < hi
