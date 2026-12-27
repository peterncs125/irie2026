"""FineLAP scores: short phrases against every 0.16 s frame of every clip, and whole texts against 10 s windows.

    python3 finelap_feats.py            (the notebook's own Python, not the project environment)

FineLAP (github.com/xiquan-li/FineLAP, Hugging Face AndreasXi/FineLAP, MIT, 0.2B parameters) is a
CLAP-like model that was also trained to align a short text with single frames of audio. Each clip
is cut into 10 s windows (the model reads about 10.24 s at once); for every window the model gives
one vector per frame and one vector for the whole window. A text scores a clip as its best frame
(or best window) anywhere in the clip, so a short sound inside a long recording can be found.

Per query, with P = its phrases (kp_make.py) and R = its 7B rewrite captions:
    frame_mean   mean over P of the best frame          every sound of the post, wherever it occurs
    frame_min    min  over P of the best frame          the least well matched sound (all must occur)
    frame_rw     mean over R of the best frame
    global_phr   mean over P of the best window         clip-level matching, as the other audio models
    global_rw    mean over R of the best window
Output: cache/finelap/feats.npz with clip_ids, train_ids, test_ids and train_<name>, test_<name>
of shape (queries, clips). Resumable: cache/finelap/partial.npz keeps the clips already scored.
This file uses no code of the project, so it runs with any Python that has torch, torchaudio,
timm, transformers, librosa and soundfile.
"""
import json
import os
import re
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parent
AUDIO, CACHE = ROOT / "data" / "audio", ROOT / "cache"
OUT = CACHE / "finelap"
SR, WIN_S, BATCH = 16000, 10, 32


def clean(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def read_wav(path, *args, **kwargs):
    wave, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(wave.T), sr


def load_model():
    import torchaudio
    from transformers import AutoModel
    torchaudio.load = read_wav  # the windows are plain wav files; this avoids torchaudio's optional decoders
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained("AndreasXi/FineLAP", trust_remote_code=True).to(device)
    model.eval()
    return model, device


def text_vectors(model, texts):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            out.append(model.get_global_text_embeds(texts[i:i + 64]).float())
    return torch.cat(out)


def windows(path):
    wave, _ = librosa.load(path, sr=SR, mono=True)
    step = SR * WIN_S
    parts = [wave[i:i + step] for i in range(0, max(len(wave), 1), step)]
    parts = [p for p in parts if len(p) >= SR] or [np.pad(wave, (0, max(0, SR - len(wave))))]
    return parts


def score_clip(model, parts, texts_t, tmp):
    """Best frame and best window of one clip for every text: two arrays of shape (n_texts,)."""
    best_frame = torch.full((texts_t.shape[0],), -1e9, device=texts_t.device)
    best_window = best_frame.clone()
    for i in range(0, len(parts), BATCH):
        paths = []
        for j, p in enumerate(parts[i:i + BATCH]):
            f = os.path.join(tmp, f"w{j}.wav")
            sf.write(f, p, SR)
            paths.append(f)
        with torch.no_grad():
            dense = model.get_dense_audio_embeds(paths).float()      # (B, T, d)
            glob = model.get_global_audio_embeds(paths).float()      # (B, d)
        best_frame = torch.maximum(best_frame, (dense @ texts_t.T).amax(dim=(0, 1)))
        best_window = torch.maximum(best_window, (glob @ texts_t.T).amax(dim=0))
    return best_frame.cpu().numpy(), best_window.cpu().numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs" / "audio_final.yaml").read_text())
    clip_ids = pd.read_csv(AUDIO / "corpus.csv").sound_id.astype(str).tolist()
    queries = {s: pd.read_json(AUDIO / s / "queries.jsonl", lines=True) for s in ("train", "test")}
    phrases = json.loads((CACHE / "text" / "phrases.json").read_text())
    rewrites = json.loads((CACHE / "text" / "rewrites" / f"{cfg['rewrite_tag']}.json").read_text())
    ids = [str(q) for s in ("train", "test") for q in queries[s].query_id]
    P = {q: [clean(p) for p in phrases[q]] for q in ids}
    R = {q: [clean(c) for c in rewrites[q]] for q in ids}
    texts = sorted({t for q in ids for t in P[q] + R[q]})
    col = {t: i for i, t in enumerate(texts)}
    print(f"{len(clip_ids)} clips, {len(ids)} queries, {len(texts)} different texts", flush=True)

    model, device = load_model()
    texts_t = text_vectors(model, texts)
    part = OUT / "partial.npz"
    frame = np.zeros((len(clip_ids), len(texts)), dtype=np.float32)
    window = np.zeros_like(frame)
    done = np.zeros(len(clip_ids), dtype=bool)
    if part.exists():
        z = np.load(part, allow_pickle=False)
        if list(z["texts"]) == texts and list(z["clip_ids"]) == clip_ids:
            frame, window, done = z["frame"], z["window"], z["done"]
    print(f"{int(done.sum())} clips already scored", flush=True)

    t0, n_win, shown = time.perf_counter(), 0, False
    with tempfile.TemporaryDirectory() as tmp:
        for c, sid in enumerate(clip_ids):
            if done[c]:
                continue
            parts = windows(AUDIO / "audio" / f"{sid}.mp3")
            frame[c], window[c] = score_clip(model, parts, texts_t, tmp)
            done[c] = True
            n_win += len(parts)
            if not shown:
                with torch.no_grad():
                    f = os.path.join(tmp, "w0.wav")
                    sf.write(f, parts[0], SR)
                    shape = tuple(model.get_dense_audio_embeds([f]).shape)
                print(f"first clip scored: frames per 10 s window and vector size = {shape[1:]}, text vectors {tuple(texts_t.shape)}", flush=True)
                shown = True
            if int(done.sum()) % 100 == 0 or c == len(clip_ids) - 1:
                np.savez(part, frame=frame, window=window, done=done, texts=np.array(texts), clip_ids=np.array(clip_ids))
                el = time.perf_counter() - t0
                print(f"  {int(done.sum())}/{len(clip_ids)} clips, {n_win} windows, {el / 60:.1f} min "
                      f"({el / max(n_win, 1):.3f} s per window)", flush=True)
    np.savez(part, frame=frame, window=window, done=done, texts=np.array(texts), clip_ids=np.array(clip_ids))

    out = dict(clip_ids=np.array(clip_ids))
    for s in ("train", "test"):
        qids = [str(q) for q in queries[s].query_id]
        out[f"{s}_ids"] = np.array(qids)
        pi, ri = [[col[t] for t in P[q]] for q in qids], [[col[t] for t in R[q]] for q in qids]
        out[f"{s}_frame_mean"] = np.stack([frame[:, i].mean(axis=1) for i in pi])
        out[f"{s}_frame_min"] = np.stack([frame[:, i].min(axis=1) for i in pi])
        out[f"{s}_frame_rw"] = np.stack([frame[:, i].mean(axis=1) for i in ri])
        out[f"{s}_global_phr"] = np.stack([window[:, i].mean(axis=1) for i in pi])
        out[f"{s}_global_rw"] = np.stack([window[:, i].mean(axis=1) for i in ri])
    np.savez(OUT / "feats.npz", **out)
    print("DONE", json.dumps(dict(clips=len(clip_ids), windows_this_run=n_win, minutes=round((time.perf_counter() - t0) / 60, 1),
                                  gpu_gib_peak=round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None)),
          flush=True)


if __name__ == "__main__":
    main()
