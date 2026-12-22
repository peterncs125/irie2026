"""Compare the original post and fixed 50/50 score fusion, using cached corpus embeddings."""
import argparse
import json
import pickle
import re
from collections import Counter

import numpy as np
import pandas as pd

from src.common.eval import ndcg_at_10
from src.significance import paired_test
from src.task1 import data
from src.task1.analysis.mechanisms import WORK, OUT
from src.task1.query.text import query_pieces
from src.task1.query.rewrite import parse_captions

AUDIO = {"clap": "clap_fusion_w10", "peav": "peav_large_w30", "msa": "clap_msa_w10"}


def read(path):
    return json.loads(path.read_text())


def controls(rows):
    result = {k: {} for k in "BCDE"}
    for q, text in rows.items():
        parts = {}
        for line in text.splitlines():
            match = re.match(r"^([BCDE])[:.)]\s*(.+)", line.strip().replace("**", ""))
            if match:
                parts.setdefault(match[1], match[2])
        if len(parts) != 4:
            print("Incomplete control group", q)
            continue
        for k in parts:
            result[k][q] = [parts[k]]
    return result


def extract(post, proposal):
    """Select only words from the post in order, without increasing multiplicities."""
    tokens = re.findall(r"\w+", post)
    wanted = Counter(re.findall(r"\w+", proposal.casefold()))
    picked = []
    for token in tokens:
        if wanted[token.casefold()]:
            picked.append(token)
            wanted[token.casefold()] -= 1
    return " ".join(picked) or post


def datasets(open_only=False):
    groups = read(WORK / "groups.json")
    ids, panel = groups["levels"], groups["panel"]
    runs = {}
    for m in (("lab", "7b") if open_only else ("lab", "7b", "terra", "luna", "sol", "astra")):
        entries = read(OUT / f"{m}.json")
        for file in [*OUT.glob(f"{m}_extra*.json"), *WORK.glob(f"{m}_extra.json")]:
            new = read(file)
            assert not set(entries) & set(new)
            entries.update(new)
        keys = panel if m in ("sol", "astra") else ids
        runs[m] = {q: entries[q]["captions"] if isinstance(entries[q], dict) else entries[q] for q in keys}
    for m in ("dense", "glimmer"):
        path = WORK / f"{m}_full.json"
        if path.exists():
            full = read(path)
            if full.keys() == ids.keys():
                runs[m] = full
    for m in list(runs):
        for suffix in ["mask", "controls"]:
            path = WORK / f"{m}_{suffix}.json"
            if not path.exists():
                continue
            rows = read(path)
            if suffix == "mask":
                runs[m + "_mask"] = rows
            else:
                for letter, texts in controls(rows).items():
                    runs[m + "_" + letter] = texts
    posts = {r.query_id: query_pieces(r.title, r.query, "title_query")[0]
             for r in data.load_queries("train").itertuples()}
    for name, rows in list(runs.items()):
        if name.endswith("_B"):
            runs[name[:-1] + "extract"] = {q: [extract(posts[q], lines[0])] for q, lines in rows.items()}
    repairs = WORK / "lab_repair.json"
    issues = {}
    if repairs.exists():
        for key, text in read(repairs).items():
            m, q = key.split("_", 1)
            text = text.replace("*", "").strip()
            label = re.search(r"\b(drift|constraint|loss|invention|excess|faithful)\b", text, re.I)
            if not label:
                continue
            corrected = re.sub(r"(?i)^(?:corrected(?: caption)?|caption|rewrite)\s*:\s*", "",
                               text[label.end():].strip(" \n-:.,"))
            lines = parse_captions(corrected)
            issue = label[1].lower()
            if issue == "faithful":
                lines = runs[m][q]
            if lines:
                issues[key] = issue
                runs.setdefault(m + "_repair", {})[q] = lines
    return runs, groups, issues


def similarities(backend, texts, ids):
    """Store one score vector per text. All comparisons share the same text and audio encoders."""
    path = WORK / (backend + "_scores.pkl")
    cache = pickle.loads(path.read_bytes()) if path.exists() else {}
    todo = sorted(set(texts) - cache.keys(), key=lambda t: (len(t), t))
    if not todo:
        return cache
    print(backend, "encoding", len(todo), flush=True)
    if backend == "caption":
        from src.common.text_embed import _embedder, DEFAULT_EMBEDDER
        from src.task1.experts.caption_audio import load_captions, caption_tag
        from src.task1.experts.caption_index import embed_clip_docs
        model = _embedder(DEFAULT_EMBEDDER)
        docs = embed_clip_docs(load_captions(ids, caption_tag()), caption_tag())
        def encode(batch):
            return model.encode(batch, normalize_embeddings=True, show_progress_bar=False) @ docs.T
    else:
        from src.task1.experts.audio_models import load_audio_model
        from src.task1.experts.embed_audio import load_window_embeddings
        from src.task1.experts.rank import ClipIndex
        tag = AUDIO[backend]
        model = load_audio_model(tag)
        index = ClipIndex(load_window_embeddings(ids, tag))
        def encode(batch):
            sims = model.embed_text(batch) @ index.matrix.T
            return np.maximum.reduceat(sims, index.starts, axis=1)
    for i in range(0, len(todo), 16):
        batch = todo[i:i + 16]
        cache.update(zip(batch, encode(batch), strict=True))
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(cache))
    tmp.replace(path)
    return cache


def summarize(scores, groups, backend):
    rows = []
    cohorts = {"all": scores.index, "panel": groups["panel"]}
    for level in ["K0", "K1", "K2", "K3"]:
        cohorts[level] = [q for q, k in groups["levels"].items() if k == level]
    for model in scores.columns.drop("original"):
        name, _, kind = model.partition("_")
        baseline = {"mask": name, "repair": name, "D": name + "_C", "E": name + "_C",
                    "C": name + "_B"}.get(kind, "original")
        refs = [baseline, "original", "7b", "lab"]
        if model == "glimmer":
            refs.extend(ref for ref in ("dense", "terra") if ref in scores)
        if kind == "C":
            refs.append(name + "_extract")
        for ref in dict.fromkeys(refs):
            if ref == model:
                continue
            for group, ids in cohorts.items():
                pair = scores.loc[ids, [ref, model]].dropna()
                if len(pair) == 0 or (len(pair) != len(ids) and group != "all"):
                    continue
                a, b = pair[ref], pair[model]
                diff, lo, hi, p = paired_test(a, b, seed=20261219)
                rows.append(dict(group=group if len(pair) == len(ids) else "available", n=len(pair),
                                 baseline=ref, model=model, before=a.mean(), after=b.mean(),
                                 diff=diff, lo=lo, hi=hi, p=p, win=(b>a).sum(), loss=(b<a).sum()))
    pd.DataFrame(rows).to_csv(WORK / f"{backend}_comparisons.csv", index=False)


def main(backend):
    runs, groups, issues = datasets()
    queries = data.load_queries("train")
    ids = data.load_corpus().sound_id.tolist()
    qrels = data.load_qrels()
    posts = {r.query_id: query_pieces(r.title, r.query, "title_query")[0] for r in queries.itertuples()}
    texts = list(posts.values()) + [s for run in runs.values() for lines in run.values() for s in lines]
    sims = similarities(backend, texts, ids)
    def metric(q, x):
        return ndcg_at_10([ids[j] for j in np.argsort(-x)[:10]], qrels[q])
    original = {q: sims[t] for q, t in posts.items()}
    scores = {"original": {q: metric(q, x) for q, x in original.items()}}
    for label, run in runs.items():
        scores[label] = {}
        for q, lines in run.items():
            rw = np.mean([sims[t] for t in lines], axis=0)
            scores[label][q] = metric(q, (original[q] + rw) / 2)
    scores = pd.DataFrame(scores).loc[list(posts)]
    scores.to_csv(WORK / f"{backend}_per_query.csv", index_label="query_id")
    print(scores.mean().round(4), flush=True)
    if issues:
        rows = []
        for key, issue in issues.items():
            m, q = key.split("_", 1)
            rows.append(dict(query=q, source=m, issue=issue, original=scores.at[q,"original"],
                             before=scores.at[q,m], after=scores.at[q,m + "_repair"]))
        pd.DataFrame(rows).to_csv(WORK / f"{backend}_repairs.csv", index=False)
    summarize(scores, groups, backend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=[*AUDIO, "caption"])
    main(parser.parse_args().backend)
