"""Synthetic training posts for the query adapters, written by the local 7B model from clip captions.

    uv run python synth_make.py [--per_clip 2]

The adapters of the final method are learned from only 279 labelled posts. Here the rewriter model
(Qwen2.5-7B-Instruct, local) writes, for every clip of the corpus, forum posts by an imaginary person
who is looking for a sound like that clip. It sees the two captioners' descriptions of the clip and
three real training posts as examples of the style (never a test post). Each synthetic post has one
known answer, its clip, so the pairs can train the adapters (exp5.py) without using any label.

Steps, all resumable:
    cache/synth/posts.json       {synthetic id: {sound_id, title, query}}
    cache/synth/rewrites.json    {synthetic id: [caption, ...]}   the usual rewrite prompt, greedy
    cache/synth/qvec_<audio tag>.npz   ids, vectors: one query vector per post (mean of rewrite + post pieces)
"""
import argparse
import gc
import json
import re

import numpy as np
import torch
import yaml

from src.common.paths import CACHE, ROOT
from src.task1 import data
from src.task1.experts.caption_audio import load_captions
from src.task1.query import rewrite
from src.task1.query.llm import chat_prompt, generate, load_chat_model
from src.task1.query.text import clean, query_pieces

DIR = CACHE / "synth"
PROMPT = """Below are {k} real posts from a forum where people ask for sound effects.

{examples}

A sound clip has been described like this by two listeners:
{captions}

Write a new forum post by someone who is looking for a sound like this clip but does not have it. \
They say what they need it for and describe the sound in their own everyday words. They have never \
seen the descriptions above, so the post must not copy their wording. Match the style and length of \
the real posts. Output exactly two parts:
Title: <the title>
Body: <the post>"""


def sample(tok, model, user_texts, seed):
    enc = tok([chat_prompt(tok, t) for t in user_texts], return_tensors="pt", padding=True).to(model.device)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=220, do_sample=True, temperature=0.9, top_p=0.9)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def parse(text):
    m = re.search(r"Title:\s*(.+?)\s*(?:\n|$)", text)
    b = re.search(r"Body:\s*(.+)", text, flags=re.S)
    title = clean(m.group(1)) if m else ""
    body = clean(b.group(1)) if b else clean(re.sub(r"Title:.*", "", text, count=1))
    if not title:
        title = " ".join(body.split()[:8])
    return (title[:200], body[:3000]) if title and body else None


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)


def write_posts(args, llm):
    cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
    cap_tags = sorted({n.split(":")[1] for n in cfg["features"] if ":" in n})
    clip_ids = data.load_corpus().sound_id.tolist()
    caps = [load_captions(clip_ids, t) for t in cap_tags]
    train = data.load_queries("train")
    path = DIR / "posts.json"
    posts = json.loads(path.read_text()) if path.exists() else {}
    todo = [(f"syn_{s}_{k}", s) for k in range(args.per_clip) for s in clip_ids if f"syn_{s}_{k}" not in posts]
    print(f"[posts] {len(posts)} written, {len(todo)} to write", flush=True)
    if not todo:
        return posts
    tok, model = llm()
    rng = np.random.default_rng(0)
    bad = 0
    for i in range(0, len(todo), args.batch):
        batch = todo[i:i + args.batch]
        prompts = []
        for _, s in batch:
            ex = train.iloc[rng.choice(len(train), 3, replace=False)]
            examples = "\n\n".join(f"Post {j + 1}\nTitle: {clean(r.title)[:200]}\nBody: {clean(r.query)[:500]}"
                                   for j, r in enumerate(ex.itertuples()))
            lines = [f"- {clean(' '.join(c[s][:2]))[:300]}" for c in caps if c[s]]
            prompts.append(PROMPT.format(k=3, examples=examples, captions="\n".join(lines) or "- (no description)"))
        for (sid, s), text in zip(batch, sample(tok, model, prompts, 7919 * (i + 1))):
            got = parse(text)
            if got:
                posts[sid] = dict(sound_id=s, title=got[0], query=got[1])
            else:
                bad += 1
        if (i // args.batch) % 10 == 0 or i + args.batch >= len(todo):
            save(path, posts)
            print(f"[posts] {len(posts)} written ({bad} unusable replies)", flush=True)
    return posts


def write_rewrites(posts, args, llm):
    path = DIR / "rewrites.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [sid for sid in posts if sid not in done]
    print(f"[rewrites] {len(done)} written, {len(todo)} to write", flush=True)
    if not todo:
        return done
    tok, model = llm()
    for i in range(0, len(todo), args.batch):
        batch = todo[i:i + args.batch]
        texts = generate(tok, model, [rewrite.PROMPT.format(title=posts[s]["title"], query=posts[s]["query"],
                                                           max_captions=rewrite.MAX_CAPTIONS) for s in batch], max_new_tokens=200)
        for s, t in zip(batch, texts):
            done[s] = rewrite.parse_captions(t) or [posts[s]["title"]]
        if (i // args.batch) % 10 == 0 or i + args.batch >= len(todo):
            save(path, done)
            print(f"[rewrites] {len(done)}/{len(posts)}", flush=True)
    return done


def embed(posts, rewrites):
    cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
    ids = sorted(posts)
    for at in sorted({n.split("@")[1] for n in cfg["features"] if "@" in n}):
        path = DIR / f"qvec_{at}.npz"
        if path.exists() and list(np.load(path, allow_pickle=False)["ids"]) == ids:
            print(f"[embed] {at}: up to date", flush=True)
            continue
        from src.task1.experts.audio_models import load_audio_model
        encoder = load_audio_model(at)
        pieces = {s: query_pieces(posts[s]["title"], posts[s]["query"], "rewrite+title_query", rewrites[s]) for s in ids}
        texts = sorted({t for p in pieces.values() for t in p}, key=lambda t: (len(t), t))
        vec = {}
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            vec.update(zip(batch, encoder.embed_text(batch), strict=True))
        q = np.stack([np.mean([vec[t] for t in pieces[s]], axis=0) for s in ids])
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        np.savez(path, ids=np.array(ids), vectors=q.astype(np.float32))
        print(f"[embed] {at}: {len(ids)} posts", flush=True)
        del encoder, vec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_clip", type=int, default=2, help="synthetic posts per clip")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    loaded = []

    def llm():
        if not loaded:
            loaded.append(load_chat_model(rewrite.DEFAULT_MODEL))
        return loaded[0]

    posts = write_posts(args, llm)
    rewrites = write_rewrites(posts, args, llm)
    loaded.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    embed({s: p for s, p in posts.items() if s in rewrites}, rewrites)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
