"""Quantify subgroup differences and recovery rates for the fixed-fusion experiments."""
import numpy as np
import pandas as pd

from src.task1.analysis.controlled_eval import WORK, OUT, read
from src.task1.analysis.rewrite_study import SEED, TYPES

BACKENDS = ["clap", "msa", "peav", "caption"]


def main():
    groups = read(WORK / "groups.json")
    levels = pd.Series(groups["levels"])
    flags = pd.read_csv(OUT / "types.csv", index_col="query_id")[TYPES].astype(bool)
    flags = flags.join(pd.get_dummies(levels, dtype=bool))
    rng = np.random.default_rng(SEED)

    def means(series):
        x = series.to_numpy()
        return x[rng.integers(len(x), size=(10000, len(x)))].mean(axis=1)

    rows, cases, blocks = [], [], []
    for backend in BACKENDS:
        scores = pd.read_csv(WORK / f"{backend}_per_query.csv", index_col="query_id")
        assert scores.index.is_unique and set(scores.index) == set(levels.index)
        scores = scores.loc[flags.index]
        for model in ["7b", "lab", "dense", "luna", "terra", "glimmer"]:
            if model not in scores:
                continue
            gain = scores[model] - scores.original
            assert gain.notna().all()
            for group, mask in flags.items():
                diff = gain[mask].mean() - gain[~mask].mean()
                lo, hi = np.percentile(means(gain[mask]) - means(gain[~mask]), [2.5, 97.5])
                rows.append(dict(backend=backend, model=model, group=group, n=mask.sum(),
                                 gain=gain[mask].mean(), contrast=diff, low=lo, high=hi))
        repairs = pd.read_csv(WORK / f"{backend}_repairs.csv")
        for (source, issue), item in repairs.groupby(["source", "issue"]):
            lost = item.before < item.original
            cases.append(dict(backend=backend, source=source, issue=issue, n=len(item),
                              losses=lost.sum(), improved=((item.after > item.before) & lost).sum(),
                              restored=((item.after >= item.original) & lost).sum(),
                              overall_change=(item.after - item.before).mean()))
        table = pd.read_csv(WORK / f"{backend}_comparisons.csv")
        blocks.append(table.assign(backend=backend))
    pd.DataFrame(rows).to_csv(WORK / "subgroups.csv", index=False)
    pd.DataFrame(cases).to_csv(WORK / "recovery.csv", index=False)
    pd.concat(blocks, ignore_index=True).to_csv(WORK / "comparisons.csv", index=False)


if __name__ == "__main__":
    main()
