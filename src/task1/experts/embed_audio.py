"""Embed every corpus clip window by window with an audio-text model. Cached and resumable.

    uv run python -m src.task1.experts.embed_audio                          # LAION-CLAP, all clips
    uv run python -m src.task1.experts.embed_audio --tag peav_large_w30     # Meta PE-AV
    uv run python -m src.task1.experts.embed_audio --limit 20               # quick smoke test

Each clip is cut into consecutive windows of the model's window length (audio_models.py).
Output: cache/audio/<tag>/<sound_id>.npy with shape (n_windows, D).
Ranking scores a clip by its best window, so a sound that occurs anywhere in a long
recording can still be found.
"""
import argparse

import librosa
import numpy as np
from tqdm import tqdm

from src.common.paths import CACHE
from src.task1 import data
from src.task1.experts.audio_models import load_audio_model

MIN_TAIL_S = 1  # a trailing piece shorter than 1 s is dropped (unless it is the whole clip)
DEFAULT_TAG = "clap_fusion_w10"


def windows(wave, win, min_tail):
    pieces = [wave[i:i + win] for i in range(0, len(wave), win)]
    if len(pieces) > 1 and len(pieces[-1]) < min_tail:
        pieces = pieces[:-1]
    return pieces


def embed_clip(model, path, batch=8):
    wave, _ = librosa.load(path, sr=model.sr, mono=True)
    if len(wave) == 0:
        wave = np.zeros(model.sr, dtype=np.float32)
    pieces = windows(wave, model.window_s * model.sr, MIN_TAIL_S * model.sr)
    return np.concatenate([model.embed_audio(pieces[i:i + batch])
                           for i in range(0, len(pieces), batch)]).astype(np.float32)


def cache_dir(tag=DEFAULT_TAG):
    return CACHE / "audio" / tag


def load_window_embeddings(sound_ids, tag=DEFAULT_TAG):
    """{sound_id: (n_windows, D) array} for every id; fails if any clip is not embedded yet."""
    d = cache_dir(tag)
    missing = [s for s in sound_ids if not (d / f"{s}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips not embedded in {d}; "
                                f"run: python -m src.task1.experts.embed_audio --tag {tag}")
    return {s: np.load(d / f"{s}.npy") for s in sound_ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only embed the first N clips")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="audio model + window, see audio_models.py")
    args = ap.parse_args()

    out = cache_dir(args.tag)
    out.mkdir(parents=True, exist_ok=True)
    corpus = data.load_corpus()
    # Shortest clips first: the bulk of the corpus is done early and progress is visible.
    ids = corpus.sort_values("duration_s").sound_id.tolist()[: args.limit]
    todo = [s for s in ids if not (out / f"{s}.npy").exists()]
    print(f"{len(ids) - len(todo)} cached, {len(todo)} to embed -> {out}")
    if not todo:
        return

    model = load_audio_model(args.tag)
    for s in tqdm(todo):
        np.save(out / f"{s}.npy", embed_clip(model, data.audio_path(s)))  # per clip, so a rerun resumes


if __name__ == "__main__":
    main()
