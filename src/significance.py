"""Is run B really better than run A, or is the difference noise? Paired tests on per-query scores.

    uv run python -m src.significance runs/<baseline> runs/<other> [runs/<other2> ...]

For each labelled split shared by the runs, compares every other run with the baseline on
the same queries:
    diff     mean per-query score difference (other - baseline)
    95% CI   bootstrap interval of that mean (resampling queries)
    p        two-sided paired randomisation test: how often randomly swapping the two
             runs' scores per query gives a mean difference at least this large.
             p < 0.05 is the usual bar for "probably real".
When many settings are compared and the best one is picked, its p-value is optimistic.
"""
import argparse

import numpy as np
import pandas as pd

N_RESAMPLES = 10000


def paired_test(a, b, n=N_RESAMPLES, seed=0):
    """a, b: per-query scores in the same query order -> (mean diff, ci_low, ci_high, p)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    observed = d.mean()
    # Randomisation: under "no difference", each query's sign of the difference is a coin flip.
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(observed) - 1e-12) + 1) / (n + 1)
    boot = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return observed, lo, hi, p


def load(run):
    df = pd.read_csv(f"{run}/per_query.csv")
    return {s: g.set_index("query_id").score for s, g in df.groupby("split")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("others", nargs="+")
    args = ap.parse_args()
    base = load(args.baseline)
    rows = []
    for run in args.others:
        other = load(run)
        for split in sorted(set(base) & set(other)):
            a, b = base[split].align(other[split], join="inner")
            diff, lo, hi, p = paired_test(a.to_numpy(), b.to_numpy())
            rows.append({"run": run.rstrip("/").split("/")[-1], "split": split, "n": len(a),
                         "baseline": round(a.mean(), 3), "run_score": round(b.mean(), 3),
                         "diff": round(diff, 3), "95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "p": round(p, 4)})
    print("baseline:", args.baseline.rstrip("/").split("/")[-1])
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
