"""Embed every corpus clip with CLAP, one embedding per 10 s window. Cached and resumable.

    uv run python -m src.task1.embed_audio                # all 2,239 clips
    uv run python -m src.task1.embed_audio --limit 20     # quick smoke test

Each clip is cut into consecutive 10 s windows (CLAP's input length). Windows shorter
than 10 s are repeat-padded by CLAP, so every window is embedded deterministically.
Output: cache/audio/<tag>/<sound_id>.npy with shape (n_windows, 512).
Ranking later combines window scores per clip (e.g. max), so a sound that occurs
anywhere in a long recording can still be found.
"""
import argparse

import librosa
import numpy as np
import torch
from tqdm import tqdm

from src.paths import CACHE
from src.task1 import data
from src.task1.clap import load_clap

SR = 48000          # CLAP's expected sample rate
WIN = 10 * SR       # CLAP's input window: 10 s
MIN_TAIL = 1 * SR   # a trailing piece shorter than 1 s is dropped (unless it is the whole clip)
DEFAULT_TAG = "clap_fusion_w10"


def windows(wave):
    pieces = [wave[i:i + WIN] for i in range(0, len(wave), WIN)]
    if len(pieces) > 1 and len(pieces[-1]) < MIN_TAIL:
        pieces = pieces[:-1]
    return pieces


def embed_clip(model, path, batch=32):
    wave, _ = librosa.load(path, sr=SR, mono=True)
    if len(wave) == 0:
        wave = np.zeros(SR, dtype=np.float32)
    pieces = windows(wave)
    out = []
    with torch.no_grad():
        for i in range(0, len(pieces), batch):
            out.append(model.get_audio_embedding_from_data(pieces[i:i + batch]))
    return np.concatenate(out).astype(np.float32)


def cache_dir(tag=DEFAULT_TAG):
    return CACHE / "audio" / tag


def load_window_embeddings(sound_ids, tag=DEFAULT_TAG):
    """{sound_id: (n_windows, D) array} for every id; fails if any clip is not embedded yet."""
    d = cache_dir(tag)
    missing = [s for s in sound_ids if not (d / f"{s}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips not embedded in {d}; run src.task1.embed_audio")
    return {s: np.load(d / f"{s}.npy") for s in sound_ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only embed the first N clips")
    ap.add_argument("--tag", default=DEFAULT_TAG)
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

    model = load_clap()
    for s in tqdm(todo):
        emb = embed_clip(model, data.audio_path(s))
        np.save(out / f"{s}.npy", emb)  # one file per clip, so an interrupted run resumes


if __name__ == "__main__":
    main()
