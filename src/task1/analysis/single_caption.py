"""Generate one caption per training query and keep raw outputs for audit."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from src.task1 import data
from src.task1.query import rewrite
from src.task1.query.llm import load_chat_model, generate
from src.task1.analysis.mechanisms import WORK, MODELS, request, save

PROMPT = rewrite.PROMPT.split("If they ask for several")[0] + (
    "Even for multiple sounds, write exactly one caption on one line. Output only that caption.")


def main(model, base, workers):
    out = WORK / f"{model}_single.json"
    prompts = {r.query_id: PROMPT.format(title=r.title, query=r.query)
               for r in data.load_queries("train").itertuples()}
    rows = json.loads(out.read_text()) if out.exists() else {}
    ids = [q for q in prompts if q not in rows]
    if not ids:
        return

    def record(q, raw):
        lines = rewrite.parse_captions(raw)
        if not lines:
            raise ValueError(q)
        rows[q] = dict(raw=raw, captions=lines[:1], multiline=len(lines)>1, long=len(lines[0].split())>20)
        save(out, rows)
        print(model, len(rows), flush=True)

    if model == "7b":
        tok, llm = load_chat_model(rewrite.DEFAULT_MODEL)
        for i in range(0, len(ids), 8):
            batch = ids[i:i+8]
            replies = generate(tok, llm, [prompts[q] for q in batch], 200)
            for q, raw in zip(batch, replies, strict=True):
                record(q, raw)
    else:
        with ThreadPoolExecutor(workers) as pool:
            for q, raw in zip(ids, pool.map(lambda k: request(base, model, prompts[k]), ids), strict=True):
                record(q, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["7b", *MODELS])
    parser.add_argument("--base", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.model, args.base, args.workers)
