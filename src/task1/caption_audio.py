"""Caption corpus clips with an open audio-language model. Cached, resumable.

    uv run python -m src.task1.caption_audio                                    # Qwen2-Audio, all clips
    uv run python -m src.task1.caption_audio --model Qwen/Qwen3-Omni-30B-A3B-Captioner --load-4bit
    uv run python -m src.task1.caption_audio --model nvidia/audio-flamingo-3-hf
    uv run python -m src.task1.caption_audio --subset gate ...                  # cheap comparison set

Supported models (one small class each, same interface):
    Qwen/Qwen2-Audio-7B-Instruct            prompted, ~16 GB in bf16
    Qwen/Qwen3-Omni-30B-A3B-Captioner       audio only (no prompt), built for detailed captions;
                                            63 GB in bf16, so --load-4bit on a 20 GB GPU
    nvidia/audio-flamingo-3-hf              prompted, ~8B parameters (non-commercial licence)

The models hear at most 30 s at a time (Qwen3-Omni's captioner also recommends <= 30 s).
Clips up to 30 s get one caption; longer clips get up to MAX_SEGMENTS captions of 30 s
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

from src.device import pick_device, require_gpu_placement
from src.paths import CACHE
from src.task1 import data

DEFAULT_MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
PROMPT_VERSION = "v1"  # default prompt version (a key of PROMPTS); part of the cache tag
SR = 16000             # sample rate of the Whisper-style audio encoders these models use
SEG_S = 30             # longest audio the models take in one go
MAX_SEGMENTS = 3
GATE_QUERIES = 100     # --subset gate: relevant clips of the first 100 train queries

# Never edit a prompt that has cached captions; add a new version instead.
PROMPTS = {
    # What is heard: source, action, acoustic character.
    "v1": ("Describe the sounds in this audio clip in one or two sentences: what is making the sound, "
           "what is happening, and its character (for example pitch, texture, rhythm, loudness, "
           "environment). If there is music or speech, say so and describe its style or mood."),
    # How people who search for sounds would name and use it: forum requests describe
    # purpose and context ("a horror riser", "a UI click") more than acoustics.
    "use": ("Listen to this sound. In one or two sentences, say what a sound designer or video editor "
            "would call this sound and what they would use it for, for example a kind of scene, game "
            "event, transition, interface action or mood. Mention the sound source if it is clear."),
}
PROMPT = PROMPTS["v1"]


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


def gate_queries():
    return sorted(data.load_qrels())[:GATE_QUERIES]


def gate_clips():
    """Clips judged relevant for the first GATE_QUERIES train queries: a small, fixed set
    on which caption models can be compared before captioning the whole corpus."""
    qrels = data.load_qrels()
    return sorted({s for q in gate_queries() for s, r in qrels[q].items() if r > 0})


def _quantisation(load_4bit):
    if not load_4bit:
        return {}
    from transformers import BitsAndBytesConfig
    return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                      bnb_4bit_compute_dtype=torch.bfloat16)}


def _device_map():
    return "auto" if pick_device() == "cuda" else "cpu"


class Qwen2AudioCaptioner:
    def __init__(self, name, load_4bit, prompt=PROMPT):
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = "left"  # generated tokens follow each prompt directly
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            name, dtype="auto", device_map=_device_map(), **_quantisation(load_4bit))
        require_gpu_placement(self.model, name)
        conversation = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"},
                                                     {"type": "text", "text": prompt}]}]
        self.prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

    def caption(self, waves):
        inputs = self.processor(text=[self.prompt] * len(waves), audio=waves, sampling_rate=SR,
                                return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=80, do_sample=False)
        return self.processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class Qwen3OmniCaptioner:
    """Audio in, detailed caption out; the model takes no text prompt."""

    MAX_TOKENS = 200  # its captions can run to paragraphs; ~150 words keeps the key content

    def __init__(self, name, load_4bit, prompt=None):  # takes no prompt
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            name, dtype="auto", device_map=_device_map(), **_quantisation(load_4bit))
        require_gpu_placement(self.model, name)
        conversation = [{"role": "user", "content": [{"type": "audio", "audio": "clip"}]}]
        self.prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

    def caption(self, waves):
        inputs = self.processor(text=[self.prompt] * len(waves), audio=waves, return_tensors="pt",
                                padding=True, use_audio_in_video=False)
        # As in the model card: move to the model's device and cast float inputs to its dtype.
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        with torch.no_grad():
            out = self.model.generate(**inputs, thinker_return_dict_in_generate=True,
                                      max_new_tokens=self.MAX_TOKENS, do_sample=False)
        out = out[0] if isinstance(out, tuple) else out  # (text, audio) when a talker is attached
        seqs = out.sequences if hasattr(out, "sequences") else out
        return self.processor.batch_decode(seqs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class AudioFlamingo3Captioner:
    """Prompted like Qwen2-Audio; its chat template reads audio from a file path."""

    def __init__(self, name, load_4bit, prompt=PROMPT):
        from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
        self.prompt = prompt
        self.processor = AutoProcessor.from_pretrained(name)
        # The checkpoint is stored in float32 (~34 GB), so dtype="auto" would not fit a 20 GB GPU
        # and accelerate would silently offload most layers to the CPU, making captioning hours
        # slower. bf16 (~17 GB) fits on the GPU.
        dtype = torch.bfloat16 if pick_device() == "cuda" else torch.float32
        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            name, dtype=dtype, device_map=_device_map(), **_quantisation(load_4bit))
        require_gpu_placement(self.model, name)

    def caption(self, waves):
        import soundfile as sf
        texts = []
        for w in waves:  # one at a time: the template loads each audio from its own file
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                sf.write(f.name, w, SR)
                conversation = [{"role": "user", "content": [{"type": "text", "text": self.prompt},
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
    "Qwen/Qwen3-Omni-30B-A3B-Captioner": Qwen3OmniCaptioner,
    "nvidia/audio-flamingo-3-hf": AudioFlamingo3Captioner,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(CAPTIONERS))
    ap.add_argument("--prompt", default="v1", choices=sorted(PROMPTS), help="caption prompt version")
    ap.add_argument("--load-4bit", action="store_true", help="load the model in 4-bit (bitsandbytes)")
    ap.add_argument("--subset", choices=["all", "gate"], default="all",
                    help="gate: only the relevant clips of the first 100 train queries")
    ap.add_argument("--limit", type=int, help="only the first N clips")
    # Qwen2-Audio's weights take ~16 GB in bf16; a batch of 8 ran out of memory on a 20 GB GPU.
    ap.add_argument("--batch", type=int, default=2, help="segments per forward pass")
    args = ap.parse_args()

    out = cache_dir(caption_tag(args.model, args.prompt))
    out.mkdir(parents=True, exist_ok=True)
    corpus = data.load_corpus()
    if args.subset == "gate":
        corpus = corpus[corpus.sound_id.isin(gate_clips())]
    corpus = corpus[: args.limit]
    todo = corpus[[not (out / f"{s}.json").exists() for s in corpus.sound_id]]
    print(f"{len(corpus) - len(todo)} cached, {len(todo)} to caption -> {out}")
    if todo.empty:
        return

    model = CAPTIONERS[args.model](args.model, args.load_4bit, PROMPTS[args.prompt])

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
