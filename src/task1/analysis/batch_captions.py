"""Batch multiple clips per forward pass while retaining the corpus caption cache format."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import librosa
import numpy as np
import torch

from src.task1 import data
from src.task1.analysis.rewrite_study import save
from src.task1.experts.caption_audio import (
    CAPTIONERS, DEFAULT_MODEL, PROMPT, SEG_S, SR, cache_dir, caption_tag, segment_starts,
)


def decode(job):
    sid, offset = job
    wave, _ = librosa.load(data.audio_path(sid), sr=SR, mono=True, offset=offset, duration=SEG_S)
    return wave if len(wave) else np.zeros(SR, np.float32)


def infer(model, waves, is_flamingo):
    if is_flamingo:
        messages = [{"role": "user", "content": [{"type": "text", "text": PROMPT}, {"type": "audio"}]}]
        prompt = model.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = model.prompt
    # The Flamingo encoder always adds a full 1500-position embedding, even
    # when the longest clip in this batch is shorter than 30 seconds.
    padding = (dict(text_kwargs={"padding": True},
                    audio_kwargs={"padding": "max_length", "max_length": SR * SEG_S})
               if is_flamingo else dict(padding=True))
    inputs = model.processor(text=[prompt] * len(waves), audio=waves, sampling_rate=SR,
                             **padding, return_tensors="pt").to(model.model.device).to(model.model.dtype)
    with torch.inference_mode():
        output = model.model.generate(**inputs, max_new_tokens=80, do_sample=False)
    return model.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main(name, batch):
    path = cache_dir(caption_tag(name))
    corpus = data.load_corpus()
    starts = {r.sound_id: segment_starts(r.duration_s) for r in corpus.itertuples()
              if not (path / f"{r.sound_id}.json").exists()}
    jobs = [(sid, st) for sid, offsets in starts.items() for st in offsets]
    if not jobs:
        return
    model = CAPTIONERS[name](name)
    pending = {}
    with ThreadPoolExecutor(3) as pool:
        for offset in range(0, len(jobs), batch):
            chunk = jobs[offset:offset+batch]
            waves = list(pool.map(decode, chunk))
            captions = infer(model, waves, name != DEFAULT_MODEL)
            for (sid, st), caption in zip(chunk, captions, strict=True):
                segments = pending.setdefault(sid, [])
                segments.append([st, caption.strip()])
                if len(segments) == len(starts[sid]):
                    save(path / f"{sid}.json", {"segments": pending.pop(sid)})
            print(offset + len(chunk), len(jobs), captions[0][:75], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CAPTIONERS, default=DEFAULT_MODEL)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    main(args.model, args.batch)
