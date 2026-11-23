"""Re-rank the top candidates with an open LLM that reads the whole post and each clip's captions.

For each (query, clip) pair the LLM is asked whether the clip could be the requested sound,
and the score is logit("Yes") - logit("No") for its first answer token. One forward pass
per pair, no sampling, so scores are deterministic. Scores are cached per pair in
cache/text/rerank_<tag>.pkl, so changing the first stage only scores new pairs.
"""
import pickle

import numpy as np
import torch
from tqdm import tqdm

from src.device import pick_device
from src.paths import CACHE

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
PROMPT_VERSION = "v1"  # bump when PROMPT changes so cached scores are not reused
MAX_POST_CHARS = 2000  # long posts are cut here to bound prompt length (~500 tokens)

PROMPT = """Someone on a sound-effects forum is looking for a sound.

Title: {title}
Post: {post}

Candidate sound, as described by an automatic audio captioner:
{captions}

Could this candidate be the sound they are looking for? Answer Yes or No."""


def rerank_tag(model_name=DEFAULT_MODEL, version=PROMPT_VERSION):
    return f"{model_name.split('/')[-1]}_{version}"


class Reranker:
    def __init__(self, model_name=DEFAULT_MODEL, batch=8):
        self.model_name, self.batch = model_name, batch
        self.path = CACHE / "text" / f"rerank_{rerank_tag(model_name)}.pkl"
        self.cache = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}
        self.tok = self.model = None

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(pickle.dumps(self.cache))

    def _load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        device_map = "auto" if pick_device() == "cuda" else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype="auto", device_map=device_map)
        # First token of each answer word as the model would write it at the start of a reply.
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tok.encode("No", add_special_tokens=False)[0]

    def _prompt(self, title, post, captions):
        text = PROMPT.format(title=title, post=post[:MAX_POST_CHARS],
                             captions="\n".join(f"- {c}" for c in captions))
        return self.tok.apply_chat_template([{"role": "user", "content": text}],
                                            tokenize=False, add_generation_prompt=True)

    def score(self, pairs):
        """pairs: list of (query_id, sound_id, title, post, captions) -> {(qid, sid): score}."""
        todo = [p for p in pairs if (p[0], p[1]) not in self.cache]
        if todo:
            if self.model is None:
                self._load()
            for i in tqdm(range(0, len(todo), self.batch), desc="rerank"):
                chunk = todo[i:i + self.batch]
                enc = self.tok([self._prompt(t, p, c) for _, _, t, p, c in chunk],
                               return_tensors="pt", padding=True).to(self.model.device)
                with torch.no_grad():
                    logits = self.model(**enc).logits[:, -1, :].float()
                margin = (logits[:, self.yes] - logits[:, self.no]).cpu().numpy()
                for (q, s, *_), m in zip(chunk, margin):
                    self.cache[(q, s)] = float(m)
                if (i // self.batch) % 50 == 49:  # save now and then so an interrupted run resumes
                    self._save()
            self._save()
        return {(p[0], p[1]): self.cache[(p[0], p[1])] for p in pairs}


def combine(first_stage, llm, weight):
    """Mix z-scored first-stage and LLM scores over one query's candidate list."""
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    return (1 - weight) * z(np.asarray(first_stage)) + weight * z(np.asarray(llm))
