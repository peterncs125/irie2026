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
