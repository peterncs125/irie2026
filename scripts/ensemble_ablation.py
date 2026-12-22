"""Rerank held-out clips after omitting one ranker. Run from repository root."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.eval import load_audio_qrels, ndcg_at_10
from src.significance import paired_test
from src.task1 import data

MODELS = ("7b", "lab", "dense", "glimmer")
ROOT = Path("runs/open_comparison")


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    adj[order] = np.minimum(1, np.maximum.accumulate(np.asarray(ps)[order] * np.arange(len(ps),0,-1)))
    return adj


def metrics(qids, clips, labels, scores):
    order = np.argsort(-scores, axis=1)[:, :10]
    return np.array([ndcg_at_10([clips[k] for k in row], labels[q])
                     for q,row in zip(qids, order, strict=True)])


def contrast(before, after):
    delta = after - before
    gain, low, high, p = paired_test(before, after)
    wins, losses = delta > 0, delta < 0
    return dict(gain=gain, low=low, high=high, p=p, win=wins.sum(), tie=(delta==0).sum(),
                loss=losses.sum(), mean_win=delta[wins].mean() if wins.any() else np.nan,
                mean_loss=delta[losses].mean() if losses.any() else np.nan)


def run(folder, out, audio=data.AUDIO):
    qids = pd.read_json(audio/"train/queries.jsonl", lines=True).query_id.tolist()
    clips = pd.read_csv(audio/"corpus.csv").sound_id.tolist()
    labels = load_audio_qrels(audio/"train/qrels.csv")
    with np.load(folder / "oof.npz", allow_pickle=False) as z:
        if z["query_id"].tolist()!=qids or z["sound_id"].tolist()!=clips:
            raise ValueError("Mismatched benchmark IDs")
        folds = z["fold"]
        matrices = {m:z[m] for m in MODELS}
    if len(set(qids))!=len(qids) or len(set(clips))!=len(clips) or set(folds)!=set(range(5)):
        raise ValueError("Duplicate IDs or invalid folds")
    for matrix in matrices.values():
        if matrix.shape != (279,2239) or not np.isfinite(matrix).all():
            raise ValueError("Invalid held-out scores")

    def score(keep):
        return metrics(qids, clips, labels, np.mean([matrices[m] for m in keep], axis=0))

    single = {m:score([m]) for m in MODELS}
    full = score(MODELS)
    reduced = {m:score([x for x in MODELS if x!=m]) for m in MODELS}
    # Current exports provide their own reference. The original archive kept it separately.
    path = folder / "rankers.csv"
    if not path.exists():
        path = folder.parent / "7b_lab_dense_glimmer/per_query.csv"
    if not path.exists():
        raise FileNotFoundError("Missing comparison scores. Run contest export-oof or extract the full replay archive.")
    ref = pd.read_csv(path, index_col=0)
    if ref.index.tolist()!=qids:
        raise ValueError("Reference query order changed")
    for m, values in dict(single, average=full, qwen_average=reduced["glimmer"]).items():
        np.testing.assert_allclose(values, ref[m], rtol=0, atol=1e-12, err_msg=m)

    rows = []
    for m, s in reduced.items():
        per_fold = [(full-s)[folds==i].mean() for i in range(5)]
        rows.append(dict(omitted=m, mean=s.mean(), **contrast(s,full),
                         positive_folds=sum(v>0 for v in per_fold),
                         **{f"fold{i}":v for i,v in enumerate(per_fold)}))
    table = pd.DataFrame(rows)
    table["holm_p"] = holm(table.p)
    by_model = pd.DataFrame([dict(model=m, **contrast(single["7b"],v))
                             for m,v in dict(single,average=full).items() if m!="7b"])
    diff = np.stack([single[m]-single["7b"] for m in MODELS[1:]])
    scores = pd.DataFrame(dict(single, average=full, fold=folds,
                               beat_all=(diff<0).all(axis=0), lost_all=(diff>0).all(axis=0),
                               mixed=(diff<0).any(axis=0)&(diff>0).any(axis=0),
                               **{"without_"+m:v for m,v in reduced.items()}), index=qids)
    out.mkdir(exist_ok=True,parents=True)
    scores.to_csv(out/"per_query.csv",index_label="query_id")
    by_model.to_csv(out/"vs_7b.csv",index=False)
    table.to_csv(out/"omissions.csv",index=False)
    print(table.round(5).to_string(index=False))
    print(scores[["beat_all","lost_all","mixed"]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"ablation")
    parser.add_argument("--inputs", type=Path, default=ROOT/"ablation")
    parser.add_argument("--audio", type=Path, default=data.AUDIO)
    args = parser.parse_args()
    run(args.inputs, args.out, args.audio)
