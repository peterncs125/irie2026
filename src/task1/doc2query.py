"""Write forum-style requests for every clip ("doc2query"), so items and queries share a style.

    uv run python -m src.task1.doc2query                 # all clips (GPU)
    uv run python -m src.task1.doc2query --limit 5       # smoke test

Users describe sounds by context, purpose and impression ("the sound in every horror
trailer"), while clip captions describe acoustics ("metallic scraping with reverb").
Instead of rewriting the query into caption language (rewrite.py), this rewrites each
clip into user language: an LLM reads the clip's captions and writes N requests that
the clip would answer. A real query is then matched against these pseudo-requests.
No relevance labels are used.
Output: cache/text/doc2query/<tag>.json = {sound_id: [request, ...]}.
"""
import argparse
import json

from tqdm import tqdm

from src.llm import generate, load_chat_model, parse_lines
from src.paths import CACHE
from src.task1 import data

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
PROMPT_VERSION = "v1"  # bump when PROMPT changes so old outputs are not reused
N_REQUESTS = 5

PROMPT = """Here is a description of a sound recording:
{captions}

Task: write {n} short example search requests for this sound, the kind a video editor, \
game developer or hobbyist would post on a sound-effects forum. Vary them: some say what \
the sound is needed for (a film, game, video or app), some describe how it sounds or feels, \
some name the source or action, some imitate the sound with a word. Each request is 1-3 \
casual sentences. Put each request on its own line. Output only the requests."""


def d2q_tag(model_name=DEFAULT_MODEL, caption_tag="", version=PROMPT_VERSION):
    """Output name: generator model + the clip captions it read + prompt version."""
    return f"{model_name.split('/')[-1]}_{version}__{caption_tag}"


def cache_path(tag):
    return CACHE / "text" / "doc2query" / f"{tag}.json"


def load_requests(tag):
    path = cache_path(tag)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run src.task1.doc2query")
    return json.loads(path.read_text())


def main():
    from src.task1.caption_audio import caption_tag as default_caption_tag, load_captions

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--caption-tag", default=default_caption_tag(), help="which clip captions to read")
    ap.add_argument("--limit", type=int, help="only the first N clips")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    path = cache_path(d2q_tag(args.model, args.caption_tag))
    done = json.loads(path.read_text()) if path.exists() else {}
    ids = data.load_corpus().sound_id.tolist()[: args.limit]
    todo = [s for s in ids if s not in done]
    print(f"{len(ids) - len(todo)} cached, {len(todo)} to generate -> {path}")
    if not todo:
        return

    captions = load_captions(todo, args.caption_tag)
    tok, model = load_chat_model(args.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in tqdm(range(0, len(todo), args.batch)):
        batch = todo[i:i + args.batch]
        texts = generate(tok, model, [PROMPT.format(captions="\n".join(f"- {c}" for c in captions[s]),
                                                    n=N_REQUESTS) for s in batch],
                         max_new_tokens=60 * N_REQUESTS)
        for s, t in zip(batch, texts):
            done[s] = parse_lines(t, N_REQUESTS) or captions[s]  # empty output: fall back to captions
        path.write_text(json.dumps(done, indent=1, ensure_ascii=False))  # saved per batch to resume


if __name__ == "__main__":
    main()
