"""Short sound-event phrases for every query, written by the local 7B model, from two sources.

    uv run python kp_make.py

The whole post and the whole short description stay in the system as they are. In addition the
rewriter model (Qwen2.5-7B-Instruct, local, greedy) lists the separate sounds a text asks for,
1 to 4 words each, so that each sound can be matched on its own (ac_scores.py, b_scores.py):
    cache/text/phrases_post.json   from the post (title + body): one list per query, whoever wrote the rewrite
    cache/text/phrases_rw.json     from the 7B short description (the rewrite captions)
Format {query_id: [phrase, ...]} with 1 to 6 phrases. Resumable.
"""
import json
import re

import pandas as pd

from src.common.paths import CACHE
from src.task1 import data
from src.task1.query import rewrite
from src.task1.query.llm import generate, load_chat_model, parse_lines
from src.task1.query.text import clean

TASK = """List the separate sounds that should be heard in the clip they want, as short labels like the \
tags of a sound library: 1 to 4 words each, for example "dog barking", "door slam", "heavy rain", \
"female scream". Name the sound itself, not what it is needed for and not a film, game or person \
it comes from. One label per line, at most 6 lines, nothing else."""
PROMPTS = {
    "post": "A person posted this request for a sound on a forum.\n\nTitle: {title}\nPost: {text}\n\n" + TASK,
    "rw": "A person is looking for a sound. It has been described like this:\n\n{text}\n\n" + TASK,
}


def tidy(lines):
    out = []
    for line in lines:
        line = re.sub(r"[\"'.;:]+$", "", clean(line)).strip().lower()
        if 0 < len(line.split()) <= 6 and line not in out:
            out.append(line)
    return out[:6]


def main():
    queries = pd.concat([data.load_queries(s) for s in ("train", "test")])
    rewrites = rewrite.load_rewrites(rewrite.rewrite_tag())
    llm = []
    for source in ("post", "rw"):
        path = CACHE / "text" / f"phrases_{source}.json"
        done = json.loads(path.read_text()) if path.exists() else {}
        rows = list(queries[~queries.query_id.isin(done)].itertuples())
        print(f"[{source}] {len(done)} written, {len(rows)} to write", flush=True)
        if rows and not llm:
            llm.append(load_chat_model(rewrite.DEFAULT_MODEL))
        for i in range(0, len(rows), 8):
            batch = rows[i:i + 8]
            if source == "post":
                prompts = [PROMPTS["post"].format(title=clean(r.title)[:300], text=clean(r.query)[:3000]) for r in batch]
            else:
                prompts = [PROMPTS["rw"].format(text="\n".join(f"- {clean(c)}" for c in rewrites[r.query_id])) for r in batch]
            for r, t in zip(batch, generate(*llm[0], prompts, max_new_tokens=80)):
                # a reply without a usable label falls back to the first words of the rewrite captions
                done[r.query_id] = tidy(parse_lines(t, 6)) or tidy([" ".join(c.split()[:6]) for c in rewrites.get(r.query_id, [r.title])]) \
                    or [" ".join(clean(r.title).lower().split()[:6]) or "sound"]
            path.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            if (i // 8) % 10 == 0:
                print(f"[{source}] {len(done)}/{len(queries)}", flush=True)
        n = [len(done[q]) for q in queries.query_id]
        print(f"[{source}] done: {sum(n) / len(n):.2f} phrases per query on average, "
              f"{len({p for q in queries.query_id for p in done[q]})} different phrases", flush=True)


if __name__ == "__main__":
    main()
