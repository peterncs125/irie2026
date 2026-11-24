"""Pick the compute device for PyTorch models."""
import torch


def pick_device():
    """"cuda" only when the GPU's architecture is in this PyTorch build, else "cpu".

    torch.cuda.is_available() can be True for an old GPU (e.g. GTX 10xx, sm_61) that the
    installed wheels were not compiled for; using it then fails at the first kernel.
    """
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if f"sm_{major}{minor}" in torch.cuda.get_arch_list():
            return "cuda"
    return "cpu"


def require_gpu_placement(model, name):
    """Stop early if a model loaded with device_map="auto" was partly placed on CPU or disk.

    When a model does not fit in GPU memory, accelerate silently offloads layers to the CPU
    (or disk). Everything still runs, but each step copies weights back and forth, which
    can turn a one-hour job into a day. Failing at load time, with the layer count, is
    better than discovering it hours later. Does nothing when running on CPU on purpose.
    """
    placement = getattr(model, "hf_device_map", None) or {}
    off = [layer for layer, dev in placement.items() if dev in ("cpu", "disk")]
    if off and pick_device() == "cuda":
        raise RuntimeError(
            f"{name}: {len(off)} of {len(placement)} parts were offloaded to CPU/disk because the "
            f"model does not fit in GPU memory (e.g. {off[:3]}). Free GPU memory, use a smaller "
            "model, load in bf16 or 4-bit, or lower the batch size.")
