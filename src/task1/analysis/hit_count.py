"""Single-case sensitivity to an explicit count on train_072. No ranker fitting."""
import csv
from pathlib import Path

import numpy as np

from src.common.eval import ndcg_at_10
from src.task1 import data
from src.task1.analysis.controlled_eval import AUDIO, WORK, datasets
from src.task1.experts.audio_models import load_audio_model
from src.task1.experts.embed_audio import load_window_embeddings
from src.task1.experts.rank import ClipIndex
from src.task1.query.text import query_pieces

QUERY = "train_072"
MODELS = ("7b", "lab", "dense", "glimmer")


def edits(model, text):
    phrase = "three distinct hits"
    if model == "7b":
        if text.count(phrase + ", ") != 1:
            raise ValueError("Changed 7B caption")
        return [text.replace(phrase + ", ", ""), text.replace(phrase, "distinct hits"),
                text.replace(phrase, "two distinct hits"), text]
    if not text.endswith("."):
        raise ValueError("Expected a full sentence")
    return [text] + [text[:-1] + ", " + s + "." for s in
                     ("distinct hits", "two distinct hits", phrase)]


def run(out):
    ids = data.load_corpus().sound_id.tolist()
    q = data.load_queries("train").set_index("query_id").loc[QUERY]
    rels = data.load_qrels()[QUERY]
    runs, _, _ = datasets(open_only=True)
    post = query_pieces(q.title, q.query, "title_query")[0]
    captions = []
    for m in MODELS:
        line, = runs[m][QUERY]
        captions.extend(edits(m, line))
    rows = []
    for backend in ("clap", "msa"):
        tag = AUDIO[backend]
        encoder = load_audio_model(tag)
        index = ClipIndex(load_window_embeddings(ids, tag))
        vectors = encoder.embed_text(captions)
        post_scores = index.clip_scores(encoder.embed_text([post]))
        scores = np.stack([index.clip_scores(v[None]) for v in vectors])
        with (WORK.parent/"followup/results"/f"{backend}_per_query.csv").open() as f:
            ref = next(row for row in csv.DictReader(f) if row["query_id"] == QUERY)
        for i, m in enumerate(MODELS):
            for j, variant in enumerate(("absent", "distinct", "two", "three")):
                n = 4*i+j
                ranking = np.argsort(-(.5*post_scores + .5*scores[n]))[:10]
                metric = ndcg_at_10([ids[k] for k in ranking], rels)
                if j == (3 if m=="7b" else 0) and abs(metric-float(ref[m])) > 1e-9:
                    raise ValueError(f"Changed baseline {backend}/{m}: {metric} vs {ref[m]}")
                rows.append(dict(backend=backend, model=m, variant=variant, ndcg=metric,
                                 top10=" ".join(ids[k] for k in ranking), caption=captions[n]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run(Path("runs/open_comparison/ablation/hit_count.csv"))
