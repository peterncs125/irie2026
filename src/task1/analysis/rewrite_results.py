"""Paired train comparisons and blinded human evaluation of rewrites."""
import argparse
import json
import random

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.significance import paired_test
from src.task1.analysis.rewrite_study import GPT, MODELS, OUT, SEED, TYPES, captions, save, tag_for

RUBRIC = ["faithfulness", "specificity", "completeness", "hallucination"]


def load_scores(folder, model, ids):
    run = json.loads((folder / f"{model}.json").read_text())
    if set(run["results"]) != set(ids):
        raise ValueError(f"{model} has different query IDs")
    if model != "original" and run["tag"] != tag_for(model, captions(model, ids)):
        raise ValueError(f"Re-run ranking for {model}. Captions changed.")
    return pd.Series({q: run["results"][q]["score"] for q in ids})


def compare(scores, flags, scope):
    rows = []
    for baseline in ("original", "7b"):
        for model in scores.columns:
            if model in ("original", baseline):
                continue
            for group in ["all", *TYPES]:
                ids = scores.index if group == "all" else flags.index[flags[group] == 1]
                if not len(ids):
                    continue
                a, b = scores.loc[ids, baseline], scores.loc[ids, model]
                diff, low, high, p = paired_test(a, b, seed=SEED)
                row = dict(scope=scope, group=group, baseline=baseline, model=model, n=len(ids),
                           before=a.mean(), after=b.mean(), gain=diff, low=low, high=high, p=p,
                           wins=(b > a).sum(), ties=(a == b).sum(), losses=(a > b).sum())
                # Compare group gains directly against their disjoint complement.
                if len(ids) < len(scores):
                    other = scores.drop(index=ids)
                    rest = (other[model] - other[baseline]).to_numpy()
                    rng = np.random.default_rng(SEED)
                    group_boot = rng.choice((b - a).to_numpy(), (10000, len(ids))).mean(axis=1)
                    rest_boot = rng.choice(rest, (10000, len(rest))).mean(axis=1)
                    row["gain_minus_rest"] = diff - rest.mean()
                    row["gap_low"], row["gap_high"] = np.quantile(group_boot - rest_boot, [.025, .975])
                rows.append(row)
    return pd.DataFrame(rows)


def blind(queries, models, sample):
    rng = random.Random(SEED)
    entries = []
    for model in sorted(models):
        for q, lines in captions(model, sample).items():
            entries.append({"query_id": q, "model": model, "caption": "\n".join(lines)})
    rng.shuffle(entries)
    key = OUT / "blind_key.json"
    if key.exists() and json.loads(key.read_text()) != entries:
        raise ValueError("Different blind set. Archive ratings and key before creating a new one.")
    save(key, entries)
    sheet = pd.DataFrame(entries).drop(columns="model").join(queries, on="query_id")
    sheet.index = [f"B{i:04d}" for i in range(len(entries))]
    sheet.index.name = "item"
    sheet[RUBRIC] = ""
    path = OUT / "blind.csv"
    if not path.exists():
        sheet[["title", "query", "caption", *RUBRIC]].to_csv(path)
    print(f"{len(sheet)} items in {path}")


def quality(folder, ratings, sample, scores):
    key = pd.DataFrame(json.loads((OUT / "blind_key.json").read_text()))
    key.index = [f"B{i:04d}" for i in range(len(key))]
    for model, block in key.groupby("model"):
        current = captions(model, sample)
        if model not in scores or any(r.caption != "\n".join(current[r.query_id]) for r in block.itertuples()):
            raise ValueError("Blind set and scores differ")
    responses = []
    for path in ratings:
        sheet = pd.read_csv(path).set_index("item", verify_integrity=True).loc[key.index]
        if not sheet.caption.equals(key.caption) or not sheet[RUBRIC].isin([0, 1, 2]).all().all():
            raise ValueError(f"{path}: verify captions and fill every rubric column with 0, 1 or 2")
        responses.append(sheet[RUBRIC])
    key[RUBRIC] = pd.concat(responses).groupby(level=0).mean()
    key["quality"] = (key.faithfulness + key.specificity + key.completeness + 2 - key.hallucination) / 4
    key["gain"] = [scores.at[r.query_id, r.model] - scores.at[r.query_id, "original"]
                   for r in key.itertuples()]
    key.to_csv(folder / "quality_items.csv", index_label="item")
    rows = []
    for model, block in key.groupby("model"):
        # One observation per query in each correlation.
        x, y = block.quality, block.gain
        rho = spearmanr(x, y).statistic if x.nunique() > 1 and y.nunique() > 1 else np.nan
        rows.append(dict(model=model, n=len(block), raters=len(ratings), mean_quality=x.mean(),
                         mean_gain=y.mean(), spearman=rho, **block[RUBRIC].mean().to_dict()))
    pd.DataFrame(rows).to_csv(folder / "quality.csv", index=False)
    wide = key.pivot(index="query_id", columns="model", values=["quality", "gain"])
    if "7b" in wide["quality"]:
        paired = []
        for model in wide["quality"].columns.drop("7b"):
            dq = wide["quality"][model] - wide["quality"]["7b"]
            dg = wide["gain"][model] - wide["gain"]["7b"]
            rho = spearmanr(dq, dg).statistic if dq.nunique() > 1 and dg.nunique() > 1 else np.nan
            paired.append(dict(model=model, n=len(dq), spearman_vs_7b=rho,
                               better_quality=(dq > 0).sum(), both_better=((dq > 0) & (dg > 0)).sum(),
                               better_quality_worse_rank=((dq > 0) & (dg < 0)).sum()))
        pd.DataFrame(paired).to_csv(folder / "quality_vs_7b.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["blind", "report"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["7b", "lab"])
    parser.add_argument("--backend", choices=["clap", "fusion"], default="clap")
    parser.add_argument("--ratings", nargs="+")
    args = parser.parse_args()
    manifest = json.loads((OUT / "manifest.json").read_text())
    sample = manifest["sample"]
    ids = list(manifest["prompts"])
    table = pd.read_csv(OUT / "types.csv", dtype={"query_id": str}).set_index("query_id", verify_integrity=True)
    if args.action == "blind":
        return blind(table[["title", "query"]], args.models, sample)
    flags = table.loc[ids, TYPES]
    if not flags.isin([0, 1]).all().all() or not flags.any(axis=1).all():
        raise ValueError("Check query type labels")
    folder = OUT / args.backend
    scores = pd.DataFrame({m: load_scores(folder, m, sample if m in GPT else ids)
                           for m in ["original", *args.models]})
    scores.to_csv(folder / "per_query.csv", index_label="query_id")
    full = scores.drop(columns=GPT, errors="ignore").loc[ids]
    results = pd.concat([compare(full, flags, "train"),
                         compare(scores.loc[sample], flags.loc[sample], "shared_sample")])
    results.to_csv(folder / "comparisons.csv", index=False)
    semantic = OUT / "semantic_types.csv"
    if semantic.exists():
        labels = pd.read_csv(semantic).set_index("query_id", verify_integrity=True).loc[ids, TYPES]
        if not labels.isin([0, 1]).all().all():
            raise ValueError("Invalid semantic labels")
        semantic_results = pd.concat([compare(full, labels, "train"),
                                      compare(scores.loc[sample], labels.loc[sample], "shared_sample")])
        semantic_results.to_csv(folder / "semantic_comparisons.csv", index=False)
    print(results[results.group == "all"].round(4).to_string(index=False))
    if args.ratings:
        quality(folder, args.ratings, sample, scores)


if __name__ == "__main__":
    main()
