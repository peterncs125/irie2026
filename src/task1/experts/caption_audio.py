"""Caption corpus clips with an open audio-language model. Cached, resumable.

    uv run python -m src.task1.experts.caption_audio                                    # Qwen2-Audio
    uv run python -m src.task1.experts.caption_audio --model nvidia/audio-flamingo-3-hf # Audio Flamingo 3

Supported models (one small class each, same interface and prompt):
    Qwen/Qwen2-Audio-7B-Instruct    ~16 GB in bf16
    nvidia/audio-flamingo-3-hf      ~8B parameters, ~17 GB in bf16 (non-commercial licence)

The models hear at most 30 s at a time. Clips up to 30 s get one caption; longer clips get up to MAX_SEGMENTS captions of 30 s
segments spread evenly over the clip, so a sound in the middle or end is still described.
Output: cache/audio/captions_<tag>/<sound_id>.json = {"segments": [[start_s, caption], ...]}
Decoding is greedy, so re-running gives the same captions.
"""
import argparse
import json
import math
import tempfile

import librosa
import numpy as np
import torch
from tqdm import tqdm

from src.common.device import pick_device, require_gpu_placement
from src.common.paths import CACHE
from src.task1 import data

DEFAULT_MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
PROMPT_VERSION = "v1"  # part of the cache tag; change it whenever PROMPT changes
SR = 16000             # sample rate of the Whisper-style audio encoders these models use
SEG_S = 30             # longest audio the models take in one go
MAX_SEGMENTS = 3

# Asks for what is heard (source, action, acoustic character). A prompt asking how a sound
# designer would name and use the sound gave much vaguer captions (caption-matching nDCG@10
# on 100 train queries: 0.09 vs 0.25).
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
        raise FileNotFoundError(f"{len(missing)} clips not captioned in {d}; run src.task1.experts.caption_audio")
    return {s: [c for _, c in json.loads((d / f"{s}.json").read_text())["segments"]] for s in sound_ids}


def _device_map():
    return "auto" if pick_device() == "cuda" else "cpu"


class Qwen2AudioCaptioner:
    def __init__(self, name):
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = "left"  # generated tokens follow each prompt directly
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            name, dtype="auto", device_map=_device_map())
        require_gpu_placement(self.model, name)
        conversation = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"},
                                                     {"type": "text", "text": PROMPT}]}]
        self.prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

    def caption(self, waves):
        inputs = self.processor(text=[self.prompt] * len(waves), audio=waves, sampling_rate=SR,
                                return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=80, do_sample=False)
        return self.processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class AudioFlamingo3Captioner:
    """Prompted like Qwen2-Audio; its chat template reads audio from a file path."""

    def __init__(self, name):
        from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(name)
        # The checkpoint is stored in float32 (~34 GB), so dtype="auto" would not fit a 20 GB GPU
        # and accelerate would silently offload most layers to the CPU, making captioning hours
        # slower. bf16 (~17 GB) fits on the GPU.
        dtype = torch.bfloat16 if pick_device() == "cuda" else torch.float32
        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            name, dtype=dtype, device_map=_device_map())
        require_gpu_placement(self.model, name)

    def caption(self, waves):
        import soundfile as sf
        texts = []
        for w in waves:  # one at a time: the template loads each audio from its own file
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                sf.write(f.name, w, SR)
                conversation = [{"role": "user", "content": [{"type": "text", "text": PROMPT},
                                                             {"type": "audio", "path": f.name}]}]
                inputs = self.processor.apply_chat_template(
                    conversation, tokenize=True, add_generation_prompt=True, return_dict=True)
                # The processor returns float32 audio features, which the bf16 audio encoder
                # does not cast itself; BatchFeature.to(dtype) casts only floating tensors.
                inputs = inputs.to(self.model.device).to(self.model.dtype)
                with torch.no_grad():
                    gen = self.model.generate(**inputs, max_new_tokens=80, do_sample=False)
                texts.append(self.processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                                         skip_special_tokens=True)[0])
        return texts


CAPTIONERS = {
    "Qwen/Qwen2-Audio-7B-Instruct": Qwen2AudioCaptioner,
    "nvidia/audio-flamingo-3-hf": AudioFlamingo3Captioner,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(CAPTIONERS))
    ap.add_argument("--limit", type=int, help="only the first N clips")
    # Qwen2-Audio's weights take ~16 GB in bf16; a batch of 8 ran out of memory on a 20 GB GPU.
    ap.add_argument("--batch", type=int, default=2, help="segments per forward pass")
    args = ap.parse_args()

    out = cache_dir(caption_tag(args.model))
    out.mkdir(parents=True, exist_ok=True)
    corpus = data.load_corpus()[: args.limit]
    todo = corpus[[not (out / f"{s}.json").exists() for s in corpus.sound_id]]
    print(f"{len(corpus) - len(todo)} cached, {len(todo)} to caption -> {out}")
    if todo.empty:
        return

    model = CAPTIONERS[args.model](args.model)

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
        for (sid, st), t in zip(batch, model.caption(waves)):
            pending.setdefault(sid, []).append([st, t.strip()])
        for sid in list(pending):
            if len(pending[sid]) == n_segments[sid]:
                (out / f"{sid}.json").write_text(json.dumps({"segments": pending.pop(sid)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
