"""Several sampled rewrites of every post by the 7B rewriter itself, with their text embeddings.

    uv run python rw_samples.py --n 5 [--temperature 0.7 --top_p 0.8] [--time 30 --timing_out t.csv]

The second Kaggle submission averages four rankers that differ only in which LLM wrote the rewrite
of the post. This script prepares the control for it: the rewriter of the final method
(Qwen2.5-7B-Instruct, the prompt of src/task1/query/rewrite.py, nothing else changed) writes n
more rewrites of each post by sampling instead of greedy decoding. exp3.py then averages rankers
over these rewrites, to see whether the gain needs different LLMs or only several rewrites.

Output, in the formats the pipeline already reads (so FeatureBuilder works with rewrite_tag=<tag>):
    cache/text/rewrites/<tag>.json                               {query_id: [caption, ...]}
    cache/text/<audio tag>_{rewrite,rewrite+title_query}_<tag>.pkl
    cache/text/bge-m3_queries_rewrite_<tag>.pkl
with <tag> = Qwen2.5-7B-Instruct_v2t07s1, ...s2, ... (t07 = temperature 0.7).
Resumable: finished queries and finished files are kept.

--time N also measures, on the first N training posts one at a time, how long one greedy rewrite
takes and how long 4 and 6 sampled rewrites take when they are generated in one call.
"""
import argparse
import gc
import json
import pickle
import time

import numpy as np
import pandas as pd
import torch
import yaml

from src.common.paths import CACHE, ROOT
from src.task1 import data
from src.task1.query import rewrite
from src.task1.query.llm import chat_prompt, generate, load_chat_model
from src.task1.query.text import query_pieces

MODES = ("rewrite", "rewrite+title_query")
MAX_NEW_TOKENS = 200  # as in rewrite.py


def sample_tags(n, temperature):
    return [f"{rewrite.rewrite_tag()}t{int(round(temperature * 10)):02d}s{k}" for k in range(1, n + 1)]


def prompt_of(r):
    return rewrite.PROMPT.format(title=r.title, query=r.query, max_captions=rewrite.MAX_CAPTIONS)


def sample(tok, model, user_texts, seed, temperature, top_p, n_return=1):
    """Sampled replies; with n_return > 1 the replies of one prompt are consecutive."""
    enc = tok([chat_prompt(tok, t) for t in user_texts], return_tensors="pt", padding=True).to(model.device)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=temperature,
                             top_p=top_p, num_return_sequences=n_return)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def write_rewrites(tags, queries, args, llm):
    for k, tag in enumerate(tags, 1):
        path = rewrite.cache_path(tag)
        done = json.loads(path.read_text()) if path.exists() else {}
        rows = list(queries[~queries.query_id.isin(done)].itertuples())
        print(f"[{tag}] {len(done)} cached, {len(rows)} to write", flush=True)
        if not rows:
            continue
        tok, model = llm()
        path.parent.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i + args.batch]
            texts = sample(tok, model, [prompt_of(r) for r in batch], 100003 * k + i, args.temperature, args.top_p)
            for r, t in zip(batch, texts):
                done[r.query_id] = rewrite.parse_captions(t) or [r.title]  # as rewrite.py: empty -> title
            path.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            if (i // args.batch) % 10 == 0:
                print(f"[{tag}] {len(done)}/{len(queries)} posts", flush=True)


def measure(queries, args, llm):
    """Seconds per post, one post at a time: 1 greedy rewrite, and 4 or 6 sampled rewrites in one call."""
    tok, model = llm()
    rows = list(queries.itertuples())[: args.time]
    cuda = torch.cuda.is_available()

    def timed(fn):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for r in rows:
            fn(r)
        if cuda:
            torch.cuda.synchronize()
        return (time.perf_counter() - t) / len(rows), (torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0)

    generate(tok, model, [prompt_of(rows[0])], MAX_NEW_TOKENS)  # warm-up
    out = []
    for label, n, fn in [("greedy_1_rewrite", 1, lambda r: generate(tok, model, [prompt_of(r)], MAX_NEW_TOKENS))] + [
            (f"sampled_{n}_rewrites_one_call", n,
             lambda r, n=n: sample(tok, model, [prompt_of(r)], 7, args.temperature, args.top_p, n_return=n))
            for n in (4, 6)]:
        s, gb = timed(fn)
        out.append(dict(setting=label, rewrites_per_post=n, posts=len(rows), s_per_post=round(s, 3), gpu_peak_gb=round(gb, 1)))
        print(f"[time] {label}: {s:.3f} s per post, GPU peak {gb:.1f} GiB", flush=True)
    return pd.DataFrame(out)


def complete(path, ids):
    if not path.exists():
        return False
    d = pickle.loads(path.read_bytes())
    return all(q in d for q in ids)


def embed(tags, queries):
    """Text embeddings of the new rewrites for every audio model and for bge-m3 (as contest.precompute)."""
    cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
    audio_tags = sorted({n.split("@")[1] for n in cfg["features"] if "@" in n})
    ids = queries.query_id.tolist()
    posts = {r.query_id: query_pieces(r.title, r.query, "title_query")[0] for r in queries.itertuples()}
    rws = {tag: rewrite.load_rewrites(tag) for tag in tags}
    for at in audio_tags:
        need = [(tag, mode) for tag in tags for mode in MODES if not complete(CACHE / "text" / f"{at}_{mode}_{tag}.pkl", ids)]
        print(f"[embed] {at}: {len(need)} files to write", flush=True)
        if not need:
            continue
        from src.task1.experts.audio_models import load_audio_model
        encoder = load_audio_model(at)
        texts = set(posts.values())
        for tag, _ in need:
            texts.update(t for q in ids for t in rws[tag][q])
        texts = sorted(texts, key=lambda t: (len(t), t))
        vectors = {}
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            vectors.update(zip(batch, encoder.embed_text(batch), strict=True))
        for tag, mode in need:
            embs = {q: np.stack([vectors[t] for t in list(rws[tag][q]) + ([posts[q]] if mode == "rewrite+title_query" else [])])
                    for q in ids}
            path = CACHE / "text" / f"{at}_{mode}_{tag}.pkl"
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(embs))
            tmp.replace(path)
        del encoder, vectors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    from src.task1.experts.caption_index import embed_query_texts
    for tag in tags:  # the same text as FeatureBuilder._text_queries
        embed_query_texts({q: " ".join(rws[tag][q]) for q in ids}, f"rewrite_{tag}")
    print("[embed] done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="sampled rewrites per post")
    ap.add_argument("--temperature", type=float, default=0.7)  # 0.7 / 0.8: the sampling settings the
    ap.add_argument("--top_p", type=float, default=0.8)        # model ships with (generation_config.json)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--time", type=int, default=0, help="also time the rewriter on the first N training posts")
    ap.add_argument("--timing_out")
    args = ap.parse_args()

    tags = sample_tags(args.n, args.temperature)
    queries = pd.concat([data.load_queries(s) for s in ("train", "test")])
    loaded = []

    def llm():
        if not loaded:
            loaded.append(load_chat_model(rewrite.DEFAULT_MODEL))
        return loaded[0]

    write_rewrites(tags, queries, args, llm)
    if args.time and args.timing_out:
        try:
            from pathlib import Path
            out = Path(args.timing_out)
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                measure(data.load_queries("train"), args, llm).to_csv(out, index=False)
        except Exception as e:  # the timing is an extra; never lose the rewrites because of it
            print(f"[time] skipped: {type(e).__name__}: {e}", flush=True)
    loaded.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    embed(tags, queries)


if __name__ == "__main__":
    main()
