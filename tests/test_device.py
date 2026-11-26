"""Checks for the early exit on models offloaded to CPU/disk (src/common/device.py)."""
import pytest

from src.common import device


class FakeModel:
    def __init__(self, placement):
        self.hf_device_map = placement


def test_offloaded_model_stops_on_gpu_machine(monkeypatch):
    monkeypatch.setattr(device, "pick_device", lambda: "cuda")
    with pytest.raises(RuntimeError, match="2 of 3 parts were offloaded"):
        device.require_gpu_placement(FakeModel({"a": 0, "b": "cpu", "c": "disk"}), "m")


@pytest.mark.parametrize("placement", [{"a": 0, "b": 0}, {}, None], ids=["all_on_gpu", "empty", "no_map"])
def test_fully_placed_model_passes(monkeypatch, placement):
    monkeypatch.setattr(device, "pick_device", lambda: "cuda")
    device.require_gpu_placement(FakeModel(placement), "m")


def test_cpu_only_machine_is_not_an_error(monkeypatch):
    monkeypatch.setattr(device, "pick_device", lambda: "cpu")
    device.require_gpu_placement(FakeModel({"a": "cpu"}), "m")
