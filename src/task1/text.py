"""Turn a forum query (title + body) into one or more text pieces for the CLAP text encoder.

CLAP reads at most 77 tokens, while a median query is ~55 words and some exceed 400,
so the choice of what to feed it matters. Modes:
    title        the subject line only
    title_query  "title. body", cut off by the tokenizer after 77 tokens
    post_windows "title. body" split into consecutive 75-token pieces, so CLAP sees the
                 whole post; the ranker averages the pieces' scores
    rewrite      the 1-3 short captions an LLM wrote for the query (see rewrite.py)
    rewrite+title_query   the captions plus the title_query text, as separate pieces
                          whose scores the ranker averages (see rank.py)
"""
import re

URL = re.compile(r"https?://\S+|www\.\S+")


# CLAP's text encoder takes 77 RoBERTa tokens, 2 of which are start/end markers.
WINDOW_TOKENS = 75
_tokenizer = None


def token_windows(text, size=WINDOW_TOKENS):
    """Split text into consecutive pieces of whole words, each at most `size` tokens of
    CLAP's tokenizer. RoBERTa tokenizes each space-separated word on its own, so a piece's
    token count is the sum of its words' counts."""
    global _tokenizer
    if _tokenizer is None:
        from transformers import RobertaTokenizer
        _tokenizer = RobertaTokenizer.from_pretrained("roberta-base")  # what laion_clap uses
    pieces, current, n = [], [], 0
    for i, word in enumerate(text.split()):
        cost = len(_tokenizer.tokenize(word if i == 0 else " " + word))
        if current and n + cost > size:
            pieces.append(" ".join(current))
            current, n = [], 0
        current.append(word)
        n += cost
    return pieces + [" ".join(current)] if current else [text]


def clean(text):
    return re.sub(r"\s+", " ", URL.sub(" ", text)).strip()


def query_pieces(title, query, mode, rewrite=None):
    """Returns a non-empty list of strings. `rewrite` (list of captions) is needed for rewrite modes."""
    if mode == "title":
        return [clean(title)]
    if mode == "title_query":
        return [clean(f"{title}. {query}")]
    if mode == "post_windows":
        return token_windows(clean(f"{title}. {query}"))
    if mode == "rewrite":
        return list(rewrite)
    if mode == "rewrite+title_query":
        return list(rewrite) + [clean(f"{title}. {query}")]
    raise ValueError(f"unknown text mode: {mode}")
