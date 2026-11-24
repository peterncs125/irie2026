"""Compare caption models cheaply on the gate set before captioning the whole corpus.

    uv run python -m src.task1.caption_gate <caption_tag> [<caption_tag> ...]

For the first 100 train queries, ranks only the clips relevant to any of them (~400, the
"gate" set captioned with --subset gate) by bge-m3 text matching against each model's
captions, using the whole post and the LLM rewrite (v2) as query text. Scores are nDCG@10
over that small candidate set, so they are only comparable with each other. The first tag
is the baseline for the paired significance tests.
"""
import argparse

import numpy as np
import pandas as pd

from src.eval import ndcg_at_10
from src.significance import paired_test
from src.task1 import data
from src.task1.caption_audio import gate_clips, gate_queries, load_captions
from src.task1.caption_index import embed_clip_docs, embed_query_texts, post_text
from src.task1.rewrite import load_rewrites

REWRITE_TAG = "Qwen2.5-7B-Instruct_v2"


def per_query_scores(tag, clips, queries, qrels):
    docs = embed_clip_docs(load_captions(clips, tag), tag)
    texts = {"post": {r.query_id: post_text(r.title, r.query) for r in queries.itertuples()}}
    rw = load_rewrites(REWRITE_TAG)
    texts["rewrite"] = {q: " ".join(rw[q]) for q in queries.query_id}
    out = {}
    for kind, t in texts.items():
        Q = embed_query_texts(t, "post" if kind == "post" else f"rewrite_{REWRITE_TAG}")
        sims = Q @ docs.T
        out[kind] = np.array([ndcg_at_10([clips[i] for i in np.argsort(-sims[qi])[:10]],
                                         {s: r for s, r in qrels[q].items() if s in set(clips)})
                              for qi, q in enumerate(queries.query_id)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    tags = ap.parse_args().tags
    clips, qids, qrels = gate_clips(), gate_queries(), data.load_qrels()
    queries = data.load_queries("train").set_index("query_id").loc[qids].reset_index()
    scores = {}
    for t in tags:
        try:
            scores[t] = per_query_scores(t, clips, queries, qrels)
        except FileNotFoundError as e:  # a captioner that failed or has not finished
            print(f"skipping {t}: {e}")
    tags = [t for t in tags if t in scores]
    rows = []
    for t in tags:
        for kind in ("post", "rewrite"):
            row = {"captions": t, "query text": kind, "nDCG@10 (gate)": round(scores[t][kind].mean(), 3)}
            if t != tags[0]:
                d, lo, hi, p = paired_test(scores[tags[0]][kind], scores[t][kind])
                row.update({"diff": round(d, 3), "95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "p": round(p, 4)})
            rows.append(row)
    print(f"{len(qids)} queries, {len(clips)} candidate clips; baseline = {tags[0]}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
