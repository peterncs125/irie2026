"""Open-weight Task 1 comparison on common folds, with automatically generated test rankings."""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold

from src.common.eval import ndcg_at_10
from src.common.paths import ROOT, RUNS, CACHE
from src.significance import paired_test
from src.task1 import data
from src.task1.analysis.mechanisms import WORK
from src.task1.analysis.rewrite_study import save, tag_for
from src.task1.learning import adapter, ltr
from src.task1.learning.features import FeatureBuilder
from src.task1.query import rewrite
from src.task1.query.text import query_pieces

DEST = RUNS / "open_comparison"
TAGS = {"7b": rewrite.rewrite_tag(), "lab": "Qwen4_Q8_v2", "dense": "Qwen38_Q8_v2"}
ORIGINAL_MODELS = list(TAGS)
TAGS["glimmer"] = "MuseGlimmer15_30B_Q8_low_v2"
AUDIO = ["clap_fusion_w10", "clap_msa_w10", "peav_large_w30"]


def prepare(model):
    tag = TAGS[model]
    if model in ("lab", "dense", "glimmer"):
        if model != "lab":
            raw = json.loads((WORK / f"{model}_full.json").read_text())
        else:
            raw = {q: item["captions"] for q, item in json.loads((WORK.parent / "lab.json").read_text()).items()}
        raw.update(json.loads((WORK / f"{model}_test.json").read_text()))
        save(rewrite.cache_path(tag), raw)
    texts = rewrite.load_rewrites(tag)
    ids = {q for s in ("train", "test") for q in data.load_queries(s).query_id}
    if texts.keys() != ids or not all(texts.values()):
        raise ValueError(f"Incomplete open model {model}")
    return texts


def training_rewrites(model, ids):
    """Use matching cached rewrites or materialize train-only text from the study."""
    source = (WORK.parent / f"{model}.json" if model in ("7b", "lab")
              else WORK / f"{model}_full.json")
    tag = TAGS[model]
    cached = rewrite.load_rewrites(tag) if rewrite.cache_path(tag).exists() else {}
    if source.exists():
        raw = json.loads(source.read_text())
    elif cached:
        raw = cached
    else:
        raise FileNotFoundError(f"Missing {source}. Generate the {model} training rewrites first.")
    rows = {}
    for q in ids:
        row = raw.get(q)
        lines = row.get("captions") if isinstance(row, dict) else row
        if (not isinstance(lines, list) or not lines or
                not all(isinstance(line, str) and line.strip() for line in lines)):
            raise ValueError(f"Missing or invalid {model} captions for {q}")
        rows[q] = lines
    if any(cached.get(q) != lines for q, lines in rows.items()):
        # Keep the original train+test cache intact and use fresh embeddings.
        tag = tag_for(model, rows)
        save(rewrite.cache_path(tag), rows)
    return tag, rows


def precompute(audio_tag, models, train_only=False):
    """Batch text encoding, keeping the existing embed_queries file format."""
    from src.task1.experts.audio_models import load_audio_model
    splits = ("train",) if train_only else ("train", "test")
    queries = pd.concat([data.load_queries(s) for s in splits])
    tags, rewrites = {}, {}
    for model in models:
        if train_only:
            tags[model], rewrites[model] = training_rewrites(model, queries.query_id)
        else:
            tags[model], rewrites[model] = TAGS[model], prepare(model)
    posts = {r.query_id: query_pieces(r.title, r.query, "title_query")[0] for r in queries.itertuples()}
    texts = set(posts.values())
    for rows in rewrites.values():
        texts.update(t for lines in rows.values() for t in lines)
    encoder = load_audio_model(audio_tag)
    texts = sorted(texts, key=lambda t: (len(t), t))
    vectors = {}
    for i in range(0, len(texts), 16):
        batch = texts[i:i + 16]
        vectors.update(zip(batch, encoder.embed_text(batch), strict=True))
    for model, rows in rewrites.items():
        for mode in ("rewrite", "rewrite+title_query"):
            path = CACHE / "text" / f"{audio_tag}_{mode}_{tags[model]}.pkl"
            path.parent.mkdir(parents=True, exist_ok=True)
            # Preserve test vectors if this tag also serves the contest pipeline.
            embs = pickle.loads(path.read_bytes()) if train_only and path.exists() else {}
            for q, lines in rows.items():
                pieces = lines + ([posts[q]] if mode == "rewrite+title_query" else [])
                embs[q] = np.stack([vectors[t] for t in pieces])
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(embs))
            tmp.replace(path)


def inner_scores(builder, queries, tag, labels, folds):
    """Rebuild adapter features for LTR fitting without any outer validation labels."""
    index = builder._index(tag)
    ids = queries.query_id.tolist()
    embs = builder._query_embs(queries, "rewrite+title_query", tag)
    vectors = adapter.query_vectors(embs, ids).astype(float)
    targets = adapter.targets(vectors, ids, labels, index)
    lam = builder.cfg["adapter"]["lam"]
    output = []
    for train, _ in folds:
        # The dual form of ridge towards identity only needs an n_queries square solve.
        adapted = np.empty_like(vectors[train])
        for a, b in KFold(5, shuffle=True, random_state=0).split(train):
            rows = train[a]
            rows = rows[np.linalg.norm(targets[rows], axis=1) > 0]
            x = vectors[rows]
            y = vectors[train[b]]
            coef = np.linalg.solve(x @ x.T + lam * np.eye(len(x)), targets[rows] - x)
            adapted[b] = y + (y @ x.T) @ coef
        adapted /= np.linalg.norm(adapted, axis=1, keepdims=True)
        sims = adapted @ index.matrix.T
        output.append(ltr.zscore_rows(np.maximum.reduceat(sims, index.starts, axis=1)))
    return output


def evaluate(models, export_oof=False):
    cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
    splits = ("train",) if export_oof else ("train", "test")
    queries = {s: data.load_queries(s) for s in splits}
    train = queries["train"].query_id.tolist()
    labels = data.load_qrels()
    clip_ids = data.load_corpus().sound_id.tolist()
    positions = {s: i for i, s in enumerate(clip_ids)}
    features = {}
    nested = {}
    folds = list(KFold(5, shuffle=True, random_state=0).split(train))
    names = cfg["features"]
    shared = [n for n in names if n.startswith("caption_post") or n == "log_duration"]
    for model in models:
        if export_oof:
            tag, _ = training_rewrites(model, train)
        else:
            prepare(model)
            tag = TAGS[model]
        builder = FeatureBuilder(dict(cfg, rewrite_tag=tag))
        print("Building", model, flush=True)
        for split, frame in queries.items():
            parts = builder.build(frame, names)
            for name, matrix in parts.items():
                key = name if name in shared else f"{model}/{name}"
                features.setdefault(key, {})[split] = matrix
        for name in names:
            if name.startswith("adapter@"):
                nested[f"{model}/{name}"] = inner_scores(
                    builder, queries["train"], name.split("@")[1], labels, folds)
        del builder

    def fit(keys):
        arrays = {s: ltr.stack_features({k: features[k][s] for k in keys}, keys) for s in queries}
        fit_args = dict(seed=0, **cfg["ltr"])
        oof = np.empty(arrays["train"].shape[:2])
        for fold, (tr, held) in enumerate(folds):
            x = arrays["train"][tr].copy()
            for col, key in enumerate(keys):
                if key in nested:
                    x[:, :, col] = nested[key][fold]
            fitted = ltr.fit(x, [train[i] for i in tr], labels, positions, **fit_args)
            oof[held] = ltr.predict(fitted, arrays["train"][held])
        if export_oof:
            return oof
        estimator = ltr.fit(arrays["train"], train, labels, positions, **fit_args)
        return oof, ltr.predict(estimator, arrays["test"])

    if export_oof:
        # Keep held-out clip scores so subset ensembles can rerank all clips.
        fold_id = np.full(len(train), -1, dtype=int)
        for fold, (_, held) in enumerate(folds):
            fold_id[held] = fold
        rankers = {m: fit([k for k in features if k in shared or k.startswith(m + "/")])
                   for m in models}
        # Compute the full comparison on the same folds without loading test queries.
        scores = dict(rankers, joint=fit(list(features)),
                      average=np.mean(list(rankers.values()), axis=0),
                      qwen_average=np.mean([rankers[m] for m in ORIGINAL_MODELS], axis=0))
        metrics = {}
        for model, values in scores.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite scores for {model}")
            metrics[model] = [ndcg_at_10([clip_ids[i] for i in np.argsort(-row)[:10]], labels[q])
                              for q, row in zip(train, values, strict=True)]
        folder = DEST / "ablation"
        folder.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(folder / "oof.npz", query_id=train, sound_id=clip_ids,
                            fold=fold_id, **rankers)
        pd.DataFrame(metrics, index=train).to_csv(folder / "rankers.csv", index_label="query_id")
        return

    test = queries["test"].query_id.tolist()

    def ranking(x):
        return [clip_ids[i] for i in np.argsort(-x)[:10]]

    results = {}
    for model in [*models, "joint", "average"]:
        if model == "average":
            results[model] = tuple(np.mean([results[m][i] for m in models], axis=0) for i in (0, 1))
        else:
            keys = [k for k in features if model == "joint" or k in shared or k.startswith(model + "/")]
            results[model] = fit(keys)
    dest = DEST if models == ORIGINAL_MODELS else DEST / "_".join(models)
    dest.mkdir(exist_ok=True, parents=True)
    if "glimmer" in models and set(ORIGINAL_MODELS).issubset(models):
        results["qwen_average"] = tuple(
            np.mean([results[m][i] for m in ORIGINAL_MODELS], axis=0) for i in (0, 1))
    rows, scores = [], {}
    for model, (oof, predictions) in results.items():
        if not np.isfinite(oof).all() or not np.isfinite(predictions).all():
            raise ValueError(f"Nonfinite scores for {model}")
        scores[model] = np.array([ndcg_at_10(ranking(x), labels[q]) for q, x in zip(train, oof, strict=True)])
        test_rows = [" ".join(ranking(x)) for x in predictions]
        pd.DataFrame({"query_id": test, "sound_ids": test_rows}).to_csv(dest / f"{model}.csv", index=False)
        diff, lo, hi, p = paired_test(scores["7b"], scores[model])
        rows.append(dict(model=model, score=scores[model].mean(), vs_7b=diff, low=lo, high=hi, p=p))
    if "qwen_average" in scores:
        for row in rows:
            diff, lo, hi, p = paired_test(scores["qwen_average"], scores[row["model"]])
            row.update(vs_qwens=diff, qwen_low=lo, qwen_high=hi, qwen_p=p)
    pd.DataFrame(scores, index=train).to_csv(dest / "per_query.csv", index_label="query_id")
    pd.DataFrame(rows).to_csv(dest / "results.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[*AUDIO, "evaluate", "export-oof"])
    parser.add_argument("--models", nargs="+", choices=TAGS, default=ORIGINAL_MODELS)
    parser.add_argument("--train-only", action="store_true", help="Precompute only training embeddings")
    args = parser.parse_args()
    if args.train_only and args.action not in AUDIO:
        parser.error("--train-only is for embedding precomputation. export-oof already uses train only.")
    if args.action == "export-oof":
        evaluate(list(TAGS), export_oof=True)
    elif args.action == "evaluate":
        if "7b" not in args.models:
            parser.error("evaluate needs the 7b baseline")
        evaluate(args.models)
    else:
        precompute(args.action, args.models, train_only=args.train_only)
