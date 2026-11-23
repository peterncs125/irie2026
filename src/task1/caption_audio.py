"""Caption every corpus clip with an open audio-language model (Qwen2-Audio). Cached, resumable.

    uv run python -m src.task1.caption_audio                # all 2,239 clips (GPU, ~16 GB)
    uv run python -m src.task1.caption_audio --limit 10     # smoke test

The model hears at most 30 s at a time. Clips up to 30 s get one caption; longer clips
get up to MAX_SEGMENTS captions of 30 s segments spread evenly over the clip, so a sound
in the middle or end of a long recording is still described.
Output: cache/audio/captions_<tag>/<sound_id>.json = {"segments": [[start_s, caption], ...]}
Decoding is greedy, so re-running gives the same captions.
"""
import argparse
import json
import math

import librosa
import numpy as np
import torch
from tqdm import tqdm

from src.device import pick_device
from src.paths import CACHE
from src.task1 import data

DEFAULT_MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
PROMPT_VERSION = "v1"  # bump when PROMPT changes so old captions are not reused
SR = 16000             # Qwen2-Audio's (Whisper encoder's) sample rate
SEG_S = 30             # longest audio the encoder accepts in one go
MAX_SEGMENTS = 3

PROMPT = ("Describe the sounds in this audio clip in one or two sentences: what is making the sound, "
          "what is happening, and its character (for example pitch, texture, rhythm, loudness, "
          "environment). If there is music or speech, say so and describe its style or mood.")


def caption_tag(model_name=DEFAULT_MODEL, version=PROMPT_VERSION):
    return f"{model_name.split('/')[-1]}_{version}"


def cache_dir(tag):
    return CACHE / "audio" / f"captions_{tag}"


def segment_starts(duration_s):
    """Start times (s) of the 30 s segments to caption, spread evenly over the clip."""
    if duration_s <= SEG_S:
        return [0.0]
    n = min(MAX_SEGMENTS, math.ceil(duration_s / SEG_S))
    return [round(float(x), 2) for x in np.linspace(0, duration_s - SEG_S, n)]


def load_captions(sound_ids, tag):
    """{sound_id: [caption, ...]}; fails if any clip is not captioned yet."""
    d = cache_dir(tag)
    missing = [s for s in sound_ids if not (d / f"{s}.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips not captioned in {d}; run src.task1.caption_audio")
    return {s: [c for _, c in json.loads((d / f"{s}.json").read_text())["segments"]] for s in sound_ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, help="only the first N clips")
    # The weights take ~16 GB in bf16; a batch of 8 ran out of memory on a 20 GB GPU.
    ap.add_argument("--batch", type=int, default=2, help="segments per forward pass")
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    out = cache_dir(caption_tag(args.model))
    out.mkdir(parents=True, exist_ok=True)
    corpus = data.load_corpus()[: args.limit]
    todo = corpus[[not (out / f"{s}.json").exists() for s in corpus.sound_id]]
    print(f"{len(corpus) - len(todo)} cached, {len(todo)} to caption -> {out}")
    if todo.empty:
        return

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"  # generated tokens follow each prompt directly
    device_map = "auto" if pick_device() == "cuda" else "cpu"
    model = Qwen2AudioForConditionalGeneration.from_pretrained(args.model, dtype="auto", device_map=device_map)
    conversation = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"},
                                                 {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

    # Work list of (sound_id, start_s); clips are written once all their segments are done.
    n_segments = {r.sound_id: len(segment_starts(r.duration_s)) for r in todo.itertuples()}
    jobs = [(r.sound_id, st) for r in todo.itertuples() for st in segment_starts(r.duration_s)]
    pending = {}
    for i in tqdm(range(0, len(jobs), args.batch)):
        batch = jobs[i:i + args.batch]
        waves = []
        for sid, st in batch:
            w, _ = librosa.load(data.audio_path(sid), sr=SR, mono=True, offset=st, duration=SEG_S)
            waves.append(w if len(w) else np.zeros(SR, dtype=np.float32))
        inputs = processor(text=[prompt] * len(batch), audio=waves, sampling_rate=SR,
                           return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        texts = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for (sid, st), t in zip(batch, texts):
            pending.setdefault(sid, []).append([st, t.strip()])
        for sid in list(pending):
            if len(pending[sid]) == n_segments[sid]:
                (out / f"{sid}.json").write_text(json.dumps({"segments": pending.pop(sid)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
