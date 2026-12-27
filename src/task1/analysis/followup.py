"""Export fixed similarities for offline replay."""
import argparse

import numpy as np
import pandas as pd

from src.task1 import data
from src.task1.analysis.controlled_eval import WORK, datasets, read, similarities
from src.task1.query.text import query_pieces

DEST = WORK.parent / "followup"
MODELS = ("7b", "lab", "dense", "glimmer")


def export(backend, include_single):
    runs, groups, _ = datasets(open_only=True)
    queries = data.load_queries("train")
    qids = queries.query_id.tolist()
    ids = data.load_corpus().sound_id.tolist()
    if (len(set(ids)) != 2239 or len(set(qids)) != 279 or set(qids) != set(groups["levels"])
            or len(ids)!=2239 or len(qids)!=279):
        raise ValueError("Unexpected benchmark version")
    variants = {"original": {r.query_id: query_pieces(r.title, r.query, "title_query")
                             for r in queries.itertuples()}}
    for name in (*MODELS, "lab_extract", "lab_C", "lab_D", "lab_repair"):
        variants[name] = runs[name]
    # Outside K2 substitute the same text, then exclude these rows from mask tests.
    targets = {q for q in qids if groups["levels"][q]=="K2"}
    if set(runs["lab_mask"]) != targets:
        raise ValueError("Wrong mask population")
    variants["lab_mask"] = {q:runs["lab_mask"].get(q,runs["lab"][q]) for q in qids}
    audit = []
    for m in MODELS:
        variants[m + "_first"] = {q: lines[:1] for q, lines in runs[m].items()}
        if include_single:
            raw = read(WORK / f"{m}_single.json")
            variants[m + "_single"] = {q: row["captions"] for q, row in raw.items()}
            audit.append(dict(model=m, n=len(raw), original_multiple=sum(len(x)>1 for x in runs[m].values()),
                              multiline=sum(x["multiline"] for x in raw.values()),
                              over20=sum(x["long"] for x in raw.values())))
    for name, rows in variants.items():
        if set(rows) != set(qids) or any(
            not isinstance(lines,list) or not lines or any(not isinstance(t,str) or not t.strip() for t in lines)
            for lines in rows.values()
        ):
            raise ValueError(f"Incomplete {name}")
    texts = [t for rows in variants.values() for lines in rows.values() for t in lines]
    cache = similarities(backend, texts, ids)
    arrays = {name: np.stack([np.mean([cache[t] for t in rows[q]], axis=0) for q in qids])
              for name, rows in variants.items()}
    folder = DEST / "inputs"
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / f"{backend}.npz", query_id=qids, sound_id=ids,
                        group=[groups["levels"][q] for q in qids], **arrays)
    if audit:
        pd.DataFrame(audit).to_csv(folder / "caption_audit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["clap","msa","peav","caption"])
    parser.add_argument("--single",action="store_true")
    args = parser.parse_args()
    export(args.action,args.single)
