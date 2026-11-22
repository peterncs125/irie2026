"""Rewrite each forum query into short audio captions with an open-weight LLM. Cached.

    uv run python -m src.task1.rewrite                       # default model, all queries
    uv run python -m src.task1.rewrite --model Qwen/Qwen2.5-3B-Instruct --limit 5

CLAP was trained on short captions such as "a dog barks in the distance", while the
queries are long posts full of context the encoder cannot use (and often cut off at
77 tokens). The LLM keeps only the description of the sound.
Output: cache/text/rewrites/<tag>.json = {query_id: [caption, ...]} (1-3 captions).
Decoding is greedy, so re-running gives the same captions.
"""
import argparse
import json
import re

import pandas as pd
import torch
from tqdm import tqdm

from src.device import pick_device
from src.paths import CACHE
from src.task1 import data

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
# Bump when PROMPT changes, so old cached captions are not mixed with new ones.
PROMPT_VERSION = "v1"
MAX_CAPTIONS = 3

PROMPT = """A user posted this request on a sound-effects forum.

Title: {title}
Post: {query}

Write a short caption (at most 20 words) describing the sound they want, as it would be heard, \
in the style of an audio dataset caption (for example: "a wooden door creaks open slowly"). \
Describe only the sound, not the user or their project. If they ask for several different sounds, \
write one caption per line, at most {max_captions} lines. Output only the captions."""


def rewrite_tag(model_name=DEFAULT_MODEL, version=PROMPT_VERSION):
    return f"{model_name.split('/')[-1]}_{version}"


def cache_path(tag):
    return CACHE / "text" / "rewrites" / f"{tag}.json"


def load_rewrites(tag):
    path = cache_path(tag)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run src.task1.rewrite")
    return json.loads(path.read_text())


def parse_captions(text):
    """LLM output -> list of caption strings, without list markers or quotes."""
    caps = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        if line:
            caps.append(line)
    return caps[:MAX_CAPTIONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, help="only the first N queries per split")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = cache_path(rewrite_tag(args.model))
    done = json.loads(path.read_text()) if path.exists() else {}
    queries = pd.concat([data.load_queries(s)[: args.limit] for s in ("train", "test")])
    todo = queries[~queries.query_id.isin(done)]
    print(f"{len(done)} cached, {len(todo)} to rewrite -> {path}")
    if todo.empty:
        return

    # Left padding: generated tokens follow the prompt directly for every row in a batch.
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    # "auto" spreads the model over the available GPUs; pick_device() rules out GPUs
    # this PyTorch build cannot run on.
    device_map = "auto" if pick_device() == "cuda" else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map=device_map)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = list(todo.itertuples())
    for i in tqdm(range(0, len(rows), args.batch)):
        batch = rows[i:i + args.batch]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": PROMPT.format(title=r.title, query=r.query, max_captions=MAX_CAPTIONS)}],
                tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=100, do_sample=False)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            done[r.query_id] = parse_captions(t) or [r.title]  # empty output: fall back to title
        path.write_text(json.dumps(done, indent=1, ensure_ascii=False))  # saved per batch to resume


if __name__ == "__main__":
    main()
