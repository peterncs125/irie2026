"""Checks for config overrides in src/run.py."""
from src.run import apply_override


def test_override_parses_yaml_values_and_nested_keys():
    cfg = {"name": "x", "reference": {"k": 5}}
    apply_override(cfg, "reference.alpha=0.5")
    apply_override(cfg, "reference.k=10")
    apply_override(cfg, "name=ref_a05")
    assert cfg == {"name": "ref_a05", "reference": {"k": 10, "alpha": 0.5}}


def test_override_creates_missing_sections():
    cfg = {}
    apply_override(cfg, "reference.text_mode=title")
    assert cfg == {"reference": {"text_mode": "title"}}
