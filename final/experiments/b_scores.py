"""Score group B: every phrase of a query against every 0.16 s frame of every clip, with FineLAP.

    python3 b_scores.py            (the notebook's own Python, not the project environment)

FineLAP (github.com/xiquan-li/FineLAP, Hugging Face AndreasXi/FineLAP, MIT, 0.2B parameters) is a
CLAP-like model that was also trained to align a short text with single frames of audio. Each clip
is cut into 10 s windows (the model reads about 10.24 s at once) and every window gives one vector
per frame. A phrase keeps its best frame anywhere in the clip, so a short sound inside a long
recording can be found. Per query: the mean and the minimum over its phrases (2 scores), for the
phrases from the post and for those from the 7B short description (kp_make.py).

Output: cache/scores/B_post.npz and B_rw.npz in the format of ac_scores.py. Resumable:
cache/finelap/partial.npz keeps the clips already scored. This file uses no code of the project,
so it runs with any Python that has torch, torchaudio, timm, transformers, librosa and soundfile.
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

ROOT = Path(__file__).resolve().parent
AUDIO, CACHE = ROOT / "data" / "audio", ROOT / "cache"
OUT = CACHE / "finelap"
SCORES = CACHE / "scores"
SOURCES = ("post", "rw")
SR, WIN_S, BATCH = 16000, 10, 32
MODEL_NAME = os.environ.get("FINELAP_NAME", "AndreasXi/FineLAP")


def clean(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def read_wav(path, *args, **kwargs):
    wave, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(wave.T), sr


def load_finelap(name=None):
    """FineLAP with its trained weights.

    The documented AutoModel.from_pretrained(name, trust_remote_code=True) fails with recent
    transformers: that function now builds the model on the 'meta' device, and FineLAP's constructor
    loads its text encoder with from_pretrained, which is refused there. So the model is built
    normally first (as older transformers did) and the checkpoint is copied in afterwards. Stops
    unless every trained weight of the model was found in the checkpoint.
    """
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    name = name or MODEL_NAME
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    model = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], name)(cfg)
    if os.path.isdir(name):
        files, get = os.listdir(name), (lambda f: os.path.join(name, f))
    else:
        from huggingface_hub import hf_hub_download, list_repo_files
        files, get = list_repo_files(name), (lambda f: hf_hub_download(name, f))
    weights = [f for f in ("model.safetensors", "pytorch_model.bin") if f in files]
    assert weights, f"no weights file in {name}: {files}"
    if weights[0].endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(get(weights[0]))
    else:
        state = torch.load(get(weights[0]), map_location="cpu")
        state = state.get("state_dict", state)
    res = model.load_state_dict(state, strict=False)
    trained = {k for k, _ in model.named_parameters()}
    lost = [k for k in res.missing_keys if k in trained]
    other = [k for k in res.missing_keys if k not in trained]
    print(f"[load] {weights[0]}: {len(state)} tensors; trained weights not found in it: {len(lost)}; "
          f"other values not found: {len(other)}; tensors of the file not used: {len(res.unexpected_keys)}", flush=True)
    if other:
        print(f"[load] WARNING values left as the constructor set them (first 10): {other[:10]}", flush=True)
    if res.unexpected_keys:
        print(f"[load] not used (first 10): {list(res.unexpected_keys)[:10]}", flush=True)
    assert not lost, f"the checkpoint lacks trained weights of the model (first 20): {lost[:20]}"
    return model


def load_model():
    import torchaudio
    torchaudio.load = read_wav  # the windows are plain wav files; this avoids torchaudio's optional decoders
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_finelap().to(device)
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
    """Best frame of one clip for every text: an array of shape (n_texts,)."""
    best_frame = torch.full((texts_t.shape[0],), -1e9, device=texts_t.device)
    for i in range(0, len(parts), BATCH):
        paths = []
        for j, p in enumerate(parts[i:i + BATCH]):
            f = os.path.join(tmp, f"w{j}.wav")
            sf.write(f, p, SR)
            paths.append(f)
        with torch.no_grad():
            dense = model.get_dense_audio_embeds(paths).float()      # (B, T, d)
        best_frame = torch.maximum(best_frame, (dense @ texts_t.T).amax(dim=(0, 1)))
    return best_frame.cpu().numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clip_ids = pd.read_csv(AUDIO / "corpus.csv").sound_id.astype(str).tolist()
    queries = {s: pd.read_json(AUDIO / s / "queries.jsonl", lines=True) for s in ("train", "test")}
    ids = [str(q) for s in ("train", "test") for q in queries[s].query_id]
    P = {}
    for src in SOURCES:
        raw = json.loads((CACHE / "text" / f"phrases_{src}.json").read_text())
        P[src] = {q: [clean(p) for p in raw[q]] for q in ids}
    texts = sorted({t for src in SOURCES for q in ids for t in P[src][q]})
    col = {t: i for i, t in enumerate(texts)}
    print(f"{len(clip_ids)} clips, {len(ids)} queries, {len(texts)} different texts", flush=True)

    model, device = load_model()
    texts_t = text_vectors(model, texts)
    part = OUT / "partial.npz"
    frame = np.zeros((len(clip_ids), len(texts)), dtype=np.float32)
    done = np.zeros(len(clip_ids), dtype=bool)
    if part.exists():
        z = np.load(part, allow_pickle=False)
        if list(z["texts"]) == texts and list(z["clip_ids"]) == clip_ids:
            frame, done = z["frame"], z["done"]
    print(f"{int(done.sum())} clips already scored", flush=True)

    t0, n_win, shown = time.perf_counter(), 0, False
    with tempfile.TemporaryDirectory() as tmp:
        for c, sid in enumerate(clip_ids):
            if done[c]:
                continue
            parts = windows(AUDIO / "audio" / f"{sid}.mp3")
            frame[c] = score_clip(model, parts, texts_t, tmp)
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
                np.savez(part, frame=frame, done=done, texts=np.array(texts), clip_ids=np.array(clip_ids))
                el = time.perf_counter() - t0
                print(f"  {int(done.sum())}/{len(clip_ids)} clips, {n_win} windows, {el / 60:.1f} min "
                      f"({el / max(n_win, 1):.3f} s per window)", flush=True)
    np.savez(part, frame=frame, done=done, texts=np.array(texts), clip_ids=np.array(clip_ids))

    SCORES.mkdir(parents=True, exist_ok=True)
    for src in SOURCES:
        out = dict(names=np.array(["finelap_frame_mean", "finelap_frame_min"]), clip_ids=np.array(clip_ids))
        for s in ("train", "test"):
            qids = [str(q) for q in queries[s].query_id]
            rows = [[col[t] for t in P[src][q]] for q in qids]
            out[f"{s}_ids"] = np.array(qids)
            out[s] = np.stack([np.stack([frame[:, r].mean(axis=1) for r in rows]),
                               np.stack([frame[:, r].min(axis=1) for r in rows])]).astype(np.float32)
        np.savez(SCORES / f"B_{src}.npz", **out)
        print(f"[B_{src}] saved", flush=True)
    print("DONE", json.dumps(dict(clips=len(clip_ids), windows_this_run=n_win, minutes=round((time.perf_counter() - t0) / 60, 1),
                                  gpu_gib_peak=round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None)),
          flush=True)


if __name__ == "__main__":
    main()
