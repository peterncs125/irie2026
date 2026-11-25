"""Checks for config overrides in src/run.py."""
from src.run import apply_override


def test_override_parses_yaml_values_and_nested_keys():
    cfg = {"name": "x", "adapter": {"lam": 5}}
    apply_override(cfg, "adapter.beta=0.5")
    apply_override(cfg, "adapter.lam=10")
    apply_override(cfg, "name=ref_a05")
    assert cfg == {"name": "ref_a05", "adapter": {"lam": 10, "beta": 0.5}}


def test_override_creates_missing_sections():
    cfg = {}
    apply_override(cfg, "adapter.text_mode=title")
    assert cfg == {"adapter": {"text_mode": "title"}}
