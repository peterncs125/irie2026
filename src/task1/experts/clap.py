"""Load a LAION-CLAP model (audio and text encoders in one shared embedding space)."""
import sys

import numpy as np
import torch

from src.common.device import pick_device
from src.common.paths import CACHE

CKPT_URL = "https://huggingface.co/lukewys/laion_clap/resolve/main/{}"
MODELS = CACHE / "models"


def _download(name):
    path = MODELS / name
    if not path.exists():
        MODELS.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CKPT_URL.format(name), str(path))
    return path


def _read_state_dict(path):
    """Read the checkpoint's weights while keeping torch.load in safe (weights_only) mode.

    The checkpoints were pickled with numpy 1.x, so the pickle names numpy objects under
    their old `numpy.core` paths. Safe mode rejects unknown objects, so the few numpy
    objects the file uses are allowlisted under those old names.
    """
    allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
               np.dtypes.Float64DType]
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    # Saved from a DataParallel wrapper: every key starts with "module.".
    return {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}


def load_clap(ckpt="630k-audioset-fusion-best.pt", fusion=True, amodel="HTSAT-tiny", device=None):
    """Return a laion_clap.CLAP_Module in eval mode on GPU if available.

    fusion=True must match a "*fusion*" checkpoint. Fusion lets the model look at
    clips longer than its 10 s window by combining a downsampled view of the whole
    clip with three random 10 s crops.
    """
    device = device or pick_device()
    # laion_clap parses sys.argv with its own training argparser when imported and when a
    # model is built, and exits on our script's flags. Hide them for those two steps.
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        import laion_clap
        model = laion_clap.CLAP_Module(enable_fusion=fusion, amodel=amodel, device=device)
    finally:
        sys.argv = argv
    state = _read_state_dict(_download(ckpt))
    expected = model.model.state_dict()
    # Newer transformers versions no longer store RoBERTa's position_ids buffer.
    state = {k: v for k, v in state.items() if k in expected}
    missing = [k for k in expected if k not in state]
    if missing:
        raise RuntimeError(f"checkpoint is missing {len(missing)} weights, e.g. {missing[:3]}")
    model.model.load_state_dict(state)
    model.model.eval()
    return model


def embed_text(model, texts):
    """(len(texts), 512) L2-normalised text embeddings.

    laion_clap squeezes the batch dimension away when given a single text, which then
    crashes inside RoBERTa, so a lone text is embedded as a batch of two copies.
    """
    batch = list(texts) * 2 if len(texts) == 1 else list(texts)
    with torch.no_grad():
        emb = model.get_text_embedding(batch)[: len(texts)]
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)
