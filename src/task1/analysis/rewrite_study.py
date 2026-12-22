"""Train-only rewrite study. See docs/research_exploration.md for the protocol."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import yaml

from src.common.eval import ndcg_at_10
from src.common.paths import ROOT, RUNS
from src.task1 import data
from src.task1.analysis.ablations import variants
from src.task1.analysis.breakdown import MEDIA
from src.task1.query import rewrite

OUT = RUNS / "rewrite_study"
SEED = 20261219
# Observable patterns for sampling. Human labels can refine these before scoring.
PATTERNS = {
    "link": r"https?://|www\.",
    "media": MEDIA,
    "negative": r"\b(?:no|not|without|except|avoid|don't|isn't|rather than)\b",
    "multiple": r"\b(?:then|followed by|both|afterwards|several|multiple)\b",
    "abstract": r"\b(?:feel\w*|mood|atmospher\w*|vibe\w*|creepy|eerie|scary|ominous|anxiety)\b",
}
TYPES = [*PATTERNS, "direct"]
GPT = ["luna", "terra", "sol", "astra"]
MODELS = ["7b", "lab", "32b", *GPT]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def prompt(row):
    return rewrite.PROMPT.format(title=row.title, query=row.query, max_captions=rewrite.MAX_CAPTIONS)


def sample_ids(labels, n=60):
    """Balance exclusive strata in priority order, redistributing unused slots."""
    rng = random.Random(SEED)
    buckets = {name: [] for name in TYPES}
    for q, row in labels.sort_index().iterrows():
        buckets[next(name for name in TYPES if row[name])].append(q)
    for ids in buckets.values():
        rng.shuffle(ids)
    chosen = []
    while len(chosen) < min(n, len(labels)):
        for ids in buckets.values():
            if ids and len(chosen) < n:
                chosen.append(ids.pop())
    return chosen


def prepare(queries):
    manifest = OUT / "manifest.json"
    prompts = {q: prompt(r) for q, r in queries.iterrows()}
    if manifest.exists():
        frozen = json.loads(manifest.read_text())
        if frozen["prompts"] != prompts:
            raise ValueError("Train set or prompt changed. Archive the previous study first.")
        return frozen["sample"]
    OUT.mkdir(parents=True, exist_ok=True)
    text = queries.title + ". " + queries["query"]
    flags = pd.DataFrame({k: text.str.contains(v, case=False) for k, v in PATTERNS.items()})
    flags["direct"] = ~flags.any(axis=1)
    ids = sample_ids(flags)
    labels = OUT / "types.csv"
    if not labels.exists():
        queries.join(flags.astype(int)).to_csv(labels)
    save(OUT / "sample_prompts.json", {q: prompts[q] for q in ids})
    save(manifest, {"seed": SEED, "sample": ids, "prompts": prompts})
    return ids


def api(base, route, body=None):
    payload = None if body is None else json.dumps(body).encode()
    req = Request(base.rstrip("/") + route, data=payload, headers={"Content-Type": "application/json"})
    if key_file := os.getenv("IRIE_KEY_FILE"):
        req.add_unredirected_header("Authorization", "Bearer " + Path(key_file).read_text().strip())
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def generate(queries, model, base):
    path = OUT / f"{model}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    pending = queries.loc[~queries.index.isin(done)]
    if pending.empty:
        return
    if model == "lab":
        ids = [m["id"] for m in api(base, "/models")["data"]]
        name = "qwen4-35b-a3b-q8_0"
        if name not in ids:
            raise ValueError(f"{name} unavailable on the tunnel, got {ids}")
        if any(r["model"] != name for r in done.values()):
            raise ValueError("Tunnel model changed during the study")
        print("Endpoint model:", name, flush=True)
    else:
        name = rewrite.DEFAULT_MODEL
        tok, llm = rewrite.load_chat_model(name)
    for q, row in pending.iterrows():
        start = time.perf_counter()
        if model == "lab":
            response = api(base, "/chat/completions", {
                "model": name, "messages": [{"role": "user", "content": prompt(row)}],
                "temperature": 0, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False},
            })
            choice = response["choices"][0]
            text = choice["message"]["content"] or ""
            if "<think>" in text:
                raise ValueError(f"Unexpected reasoning text for {q}. Check reasoning mode.")
        else:
            text = rewrite.generate(tok, llm, [prompt(row)], max_new_tokens=200)[0]
        done[q] = {"model": name, "seconds": time.perf_counter() - start, "raw": text,
                   "captions": rewrite.parse_captions(text) or [row.title]}
        if model == "lab":
            done[q]["finish_reason"] = choice.get("finish_reason")
        save(path, done)
        print(f"{model} {len(done)}/{len(queries)}", flush=True)


def captions(model, ids):
    """Read cached train captions or agent outputs keyed by the frozen query IDs."""
    path = OUT / f"{model}.json"
    if model == "7b" and not path.exists():
        raw = rewrite.load_rewrites(rewrite.rewrite_tag())
    else:
        raw = json.loads(path.read_text())
    out = {}
    for q in ids:
        value = raw[q]
        lines = value["captions"] if isinstance(value, dict) else value
        if not isinstance(lines, list) or not 1 <= len(lines) <= 3 or not all(
            isinstance(s, str) and s.strip() for s in lines
        ):
            raise ValueError(f"Invalid captions for {model} {q}")
        out[q] = lines
    return out


def tag_for(model, texts):
    # Existing embedding caches are keyed by tag + query ID. Content changes need a new tag.
    digest = hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()[:16]
    return f"study_{model}_{digest}"


def rank(model, queries, backend):
    from src.task1.learning.features import FeatureBuilder
    from src.task1.learning import ltr

    cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
    if model == "original":
        cfg = variants(cfg)["no_rewrite"][2]
        tag = "original"
    else:
        texts = captions(model, queries.index)
        tag = tag_for(model, texts)
        save(rewrite.cache_path(tag), texts)
        cfg["rewrite_tag"] = tag
    fb = FeatureBuilder(cfg)
    qrels = data.load_qrels()
    ids = queries.index.tolist()
    frame = queries.reset_index()
    if backend == "clap":
        mode = "title_query" if model == "original" else "rewrite+title_query"
        scores = fb._audio(frame, mode, "clap_fusion_w10")
    else:
        if model in GPT:
            raise ValueError("Use CLAP for the shared sample. Fusion needs all train rewrites.")
        features = fb.build(frame, cfg["features"])
        x = ltr.stack_features(features, cfg["features"])
        scores = ltr.out_of_fold_scores(x, ids, qrels, {s: i for i, s in enumerate(fb.clip_ids)},
                                       **cfg["ltr"])
    results = {}
    for q, values in zip(ids, scores, strict=True):
        ranking = [fb.clip_ids[i] for i in np.argsort(-values)[:10]]
        results[q] = {"score": ndcg_at_10(ranking, qrels[q]), "ranking": ranking}
    save(OUT / backend / f"{model}.json", {"tag": tag, "results": results})
    print(backend, model, len(ids), np.mean([r["score"] for r in results.values()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "generate", "rank"])
    parser.add_argument("--models", nargs="+", choices=["original", *MODELS])
    parser.add_argument("--backend", choices=["clap", "fusion"], default="clap")
    parser.add_argument("--base", default="http://127.0.0.1:18080/v1")
    args = parser.parse_args()
    queries = data.load_queries("train").set_index("query_id", verify_integrity=True)
    sample = prepare(queries)
    print(f"Train {len(queries)}, shared sample {len(sample)} in {OUT}")
    if args.action == "generate":
        for model in args.models or ["lab"]:
            if model not in ("lab", "7b"):
                parser.error("Generation supports lab and 7b. Import other captions as JSON.")
            if model == "7b" and rewrite.cache_path(rewrite.rewrite_tag()).exists():
                cached = captions("7b", queries.index)
                if not (OUT / "7b.json").exists():
                    save(OUT / "7b.json", {q: {"captions": v} for q, v in cached.items()})
                print("Using existing 7B rewrites")
                continue
            generate(queries, model, args.base)
    if args.action == "rank":
        for model in args.models or ["original", "7b", "lab"]:
            rank(model, queries.loc[sample] if model in GPT else queries, args.backend)


if __name__ == "__main__":
    main()
