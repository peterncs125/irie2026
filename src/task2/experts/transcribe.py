"""Transcribe the speech of every video with faster-whisper. Cached and resumable.

    uv run python -m src.task2.experts.transcribe                           # all videos (large-v3)
    uv run python -m src.task2.experts.transcribe --model small --limit 5   # smoke test with a smaller model

Whisper detects the spoken language itself, so multilingual videos need no setup.
Output: cache/video/transcripts_<model>/<video_id>.json with
    {"text": ..., "language": ..., "language_prob": ...}
Videos without speech get empty or near-empty text (the VAD filter skips music/silence).
"""
import argparse
import json

from tqdm import tqdm

from src.common.device import pick_device
from src.common.paths import CACHE
from src.task2 import data


def _preload_cublas12():
    """Load the CUDA 12 cuBLAS libraries from the nvidia-cublas-cu12 wheel.

    ctranslate2 (faster-whisper's engine) is built for CUDA 12 and dlopen()s
    "libcublas.so.12" when it first runs on GPU. The PyTorch wheels only ship CUDA 13
    libraries, and the pip-installed ones are not on the linker's search path, so they are
    loaded here by absolute path; the later dlopen by name then reuses them.
    libcublasLt must come first because libcublas needs it and has no RUNPATH to find it.
    """
    import ctypes
    from pathlib import Path

    try:
        import nvidia.cublas.lib
    except ImportError:  # CPU-only machine or wheel not installed: nothing to do
        return
    lib = Path(nvidia.cublas.lib.__path__[0])
    for name in ("libcublasLt.so.12", "libcublas.so.12"):
        ctypes.CDLL(str(lib / name), mode=ctypes.RTLD_GLOBAL)


def cache_dir(model_size):
    return CACHE / "video" / f"transcripts_{model_size}"


def load_transcripts(video_ids, model_size):
    """{video_id: transcript dict}; fails if any video is not transcribed yet."""
    d = cache_dir(model_size)
    missing = [v for v in video_ids if not (d / f"{v}.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos not transcribed in {d}; run src.task2.experts.transcribe")
    return {v: json.loads((d / f"{v}.json").read_text()) for v in video_ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3", help="Whisper size: tiny/base/small/medium/large-v3")
    ap.add_argument("--limit", type=int, help="only the first N videos")
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    out = cache_dir(args.model)
    out.mkdir(parents=True, exist_ok=True)
    ids = data.load_video_ids()[: args.limit]
    todo = [v for v in ids if not (out / f"{v}.json").exists()]
    print(f"{len(ids) - len(todo)} cached, {len(todo)} to transcribe -> {out}")
    if not todo:
        return

    device = pick_device()
    if device == "cuda":
        _preload_cublas12()
    # int8 keeps CPU inference fast; float16 is the usual choice on GPU.
    model = WhisperModel(args.model, device=device, compute_type="float16" if device == "cuda" else "int8")
    for v in tqdm(todo):
        segments, info = model.transcribe(str(data.video_path(v)), vad_filter=True, beam_size=5)
        text = " ".join(s.text.strip() for s in segments)  # the generator runs the decoding here
        rec = {"text": text, "language": info.language, "language_prob": round(info.language_probability, 3)}
        (out / f"{v}.json").write_text(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
