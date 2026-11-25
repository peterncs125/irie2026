"""Rewrite each forum query into short audio captions with an open-weight LLM. Cached.

    uv run python -m src.task1.rewrite                       # default model and prompt
    uv run python -m src.task1.rewrite --prompt v1           # an earlier prompt version
    uv run python -m src.task1.rewrite --model Qwen/Qwen2.5-3B-Instruct --limit 5
    uv run python -m src.task1.rewrite --model Qwen/Qwen2.5-32B-Instruct --load-4bit

CLAP was trained on short captions such as "a dog barks in the distance", while the
queries are long posts full of context the encoder cannot use (and often cut off at
77 tokens). The LLM keeps only the description of the sound.
Prompt versions (kept side by side so their results can be compared):
    v1  plain caption of the wanted sound
    v2  also resolves named films/games/songs into how the sound is heard, and keeps the
        details that distinguish it, phrased positively (text embedders largely ignore
        "not", so "not a hip-hop scratch" would match hip-hop scratches)
    v3  like v2, but one fuller caption (up to 45 words, still under CLAP's 77 tokens) that
        keeps every acoustic detail from the whole post
Output: cache/text/rewrites/<tag>.json = {query_id: [caption, ...]} (1-3 captions).
Decoding is greedy, so re-running gives the same captions.
"""
import argparse
import json

import pandas as pd
from tqdm import tqdm

from src.llm import generate, load_chat_model, parse_lines
from src.paths import CACHE
from src.task1 import data

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_PROMPT = "v2"
MAX_CAPTIONS = 3

# Never edit a prompt that has cached outputs; add a new version instead.
PROMPTS = {
    "v1": """A user posted this request on a sound-effects forum.

Title: {title}
Post: {query}

Write a short caption (at most 20 words) describing the sound they want, as it would be heard, \
in the style of an audio dataset caption (for example: "a wooden door creaks open slowly"). \
Describe only the sound, not the user or their project. If they ask for several different sounds, \
write one caption per line, at most {max_captions} lines. Output only the captions.""",

    "v2": """A user posted this request on a sound-effects forum.

Title: {title}
Post: {query}

Write a caption of the sound they want, for a search engine that matches audio captions. \
The caption is one plain sentence of at most 20 words that says what is heard: the source, \
the action, and the acoustic details that make this sound different from similar ones \
(pitch, length, texture, loudness, processing such as reverb or distortion). \
If the post names a film, game, show, song or famous sound, use what you know about that \
sound to describe how it actually sounds, without repeating the name. \
Describe what the sound should be like, never what it should not be like. \
Leave out the user's project and any other context. \
If they ask for several different sounds, write one caption for each, one per line, \
at most {max_captions} lines. Output only the captions.""",

    "v3": """A user posted this request on a sound-effects forum.

Title: {title}
Post: {query}

Write a caption of the sound they want, for a search engine that matches audio captions. \
Read the whole post and keep every detail about how the sound is heard: the source, the \
action, and acoustic details such as pitch, length, texture, loudness, rhythm, mood, and \
processing such as reverb or distortion. The caption is one plain description of at most \
45 words. If the post names a film, game, show, song or famous sound, use what you know \
about that sound to describe how it actually sounds, without repeating the name. \
Describe what the sound should be like, never what it should not be like. \
Leave out the user's project and any other context. \
If they ask for several different sounds, write one caption for each, one per line, \
at most {max_captions} lines. Output only the captions.""",
}


def rewrite_tag(model_name=DEFAULT_MODEL, version=DEFAULT_PROMPT):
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
    return parse_lines(text, MAX_CAPTIONS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, choices=sorted(PROMPTS))
    ap.add_argument("--load-4bit", action="store_true", help="4-bit weights, e.g. for a 32B model on 20 GB")
    ap.add_argument("--limit", type=int, help="only the first N queries per split")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    path = cache_path(rewrite_tag(args.model, args.prompt))
    done = json.loads(path.read_text()) if path.exists() else {}
    queries = pd.concat([data.load_queries(s)[: args.limit] for s in ("train", "test")])
    todo = queries[~queries.query_id.isin(done)]
    print(f"{len(done)} cached, {len(todo)} to rewrite -> {path}")
    if todo.empty:
        return

    tok, model = load_chat_model(args.model, load_4bit=args.load_4bit)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = list(todo.itertuples())
    for i in tqdm(range(0, len(rows), args.batch)):
        batch = rows[i:i + args.batch]
        prompt = PROMPTS[args.prompt]
        texts = generate(tok, model, [prompt.format(title=r.title, query=r.query, max_captions=MAX_CAPTIONS)
                                      for r in batch], max_new_tokens=200)
        for r, t in zip(batch, texts):
            done[r.query_id] = parse_captions(t) or [r.title]  # empty output: fall back to title
        path.write_text(json.dumps(done, indent=1, ensure_ascii=False))  # saved per batch to resume


if __name__ == "__main__":
    main()
