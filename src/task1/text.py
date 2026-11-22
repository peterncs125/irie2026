"""Turn a forum query (title + body) into one or more text pieces for the CLAP text encoder.

CLAP reads at most 77 tokens, while a median query is ~55 words and some exceed 400,
so the choice of what to feed it matters. Modes:
    title        the subject line only
    title_query  "title. body", cut off by the tokenizer after 77 tokens
    chunks       the title plus each sentence/line of the body as separate pieces;
                 the ranker then combines the pieces' scores (see rank.py)
"""
import re

URL = re.compile(r"https?://\S+|www\.\S+")
# Split on sentence ends and line breaks.
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
MIN_WORDS = 3  # shorter pieces ("Thanks!", "Hi guys!") carry no sound description


def clean(text):
    return re.sub(r"\s+", " ", URL.sub(" ", text)).strip()


def query_pieces(title, query, mode):
    """Returns a non-empty list of strings."""
    if mode == "title":
        return [clean(title)]
    if mode == "title_query":
        return [clean(f"{title}. {query}")]
    if mode == "chunks":
        body = [clean(s) for s in SPLIT.split(URL.sub(" ", query))]
        return [clean(title)] + [s for s in body if len(s.split()) >= MIN_WORDS]
    raise ValueError(f"unknown text mode: {mode}")
