"""Re-rank the top candidates with an audio-language model that *listens* to each clip.

For each (query, clip) pair, Qwen2-Audio reads the forum post, hears the clip, and is asked
whether the clip could be the wanted sound. The score is logit("Yes") - logit("No") for its
first answer token: one forward pass, no sampling, so scores are deterministic.

The model hears at most 30 s. For longer clips it hears the 30 s around the 10 s window
that best matched the query in CLAP, i.e. the part the clip was ranked for.
Scores are cached per (query, clip) in cache/text/audio_rerank_<tag>.pkl, so changing the
first stage only scores new pairs.
"""
import pickle

import librosa
import numpy as np
import torch
from tqdm import tqdm

from src.device import pick_device, require_gpu_placement
from src.paths import CACHE
from src.task1 import data

DEFAULT_MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
PROMPT_VERSION = "v1"  # bump when the prompt changes so cached scores are not reused
SR = 16000             # Qwen2-Audio's sample rate
LISTEN_S = 30          # longest audio the model hears in one go
WINDOW_S = 10          # CLAP window length, to locate the best-matching part
MAX_POST_CHARS = 1500  # bounds prompt length; the opening of a post carries most of the request

REQUEST = "Someone on a sound-effects forum is looking for a sound.\n\nTitle: {title}\nPost: {post}\n\nHere is a candidate clip:\n"
QUESTION = "Could this clip be the sound they are looking for, or a good substitute for it? Answer Yes or No."


def listen_offset(best_window, duration_s):
    """Start (s) of the 30 s the model hears: centred on CLAP's best 10 s window, inside the clip."""
    centre = best_window * WINDOW_S + WINDOW_S / 2
    return float(min(max(0.0, centre - LISTEN_S / 2), max(0.0, duration_s - LISTEN_S)))


class AudioReranker:
    def __init__(self, model_name=DEFAULT_MODEL, batch=2):
        self.model_name, self.batch = model_name, batch
        self.path = CACHE / "text" / f"audio_rerank_{model_name.split('/')[-1]}_{PROMPT_VERSION}.pkl"
        self.cache = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}
        self.model = None

    def _load(self):
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.processor.tokenizer.padding_side = "left"  # last position = next token for every row
        device_map = "auto" if pick_device() == "cuda" else "cpu"
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            self.model_name, dtype="auto", device_map=device_map).eval()
        require_gpu_placement(self.model, self.model_name)
        tok = self.processor.tokenizer
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]

    def prompt(self, title, post):
        conversation = [{"role": "user", "content": [
            {"type": "text", "text": REQUEST.format(title=title, post=post[:MAX_POST_CHARS])},
            {"type": "audio", "audio_url": "clip"},
            {"type": "text", "text": QUESTION},
        ]}]
        return self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(pickle.dumps(self.cache))

    def score(self, pairs):
        """pairs: list of (query_id, sound_id, title, post, offset_s) -> {(qid, sid): score}."""
        todo = [p for p in pairs if (p[0], p[1]) not in self.cache]
        if todo:
            if self.model is None:
                self._load()
            for i in tqdm(range(0, len(todo), self.batch), desc="audio rerank"):
                chunk = todo[i:i + self.batch]
                waves = []
                for _, sid, _, _, offset in chunk:
                    w, _ = librosa.load(data.audio_path(sid), sr=SR, mono=True, offset=offset, duration=LISTEN_S)
                    waves.append(w if len(w) else np.zeros(SR, dtype=np.float32))
                inputs = self.processor(text=[self.prompt(t, p) for _, _, t, p, _ in chunk], audio=waves,
                                        sampling_rate=SR, return_tensors="pt", padding=True).to(self.model.device)
                with torch.no_grad():
                    logits = self.model(**inputs).logits[:, -1, :].float()
                margin = (logits[:, self.yes] - logits[:, self.no]).cpu().numpy()
                for (q, s, *_), m in zip(chunk, margin):
                    self.cache[(q, s)] = float(m)
                if (i // self.batch) % 100 == 99:  # save now and then so an interrupted run resumes
                    self._save()
            self._save()
        return {(p[0], p[1]): self.cache[(p[0], p[1])] for p in pairs}
