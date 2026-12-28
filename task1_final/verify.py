"""Compare two submission files (Task 1 or Task 2): are the top-10 lists the same?

    uv run python -m task1_final.verify <reproduced.csv> <reference.csv>

Prints, over the test queries: how many have the same ten items in the same order, how many have the same
ten items in any order, and the mean overlap of the two top-10 lists. Exit code 0 when every query has the
same ten items in the same order, 1 otherwise. Only file contents are compared; no model is run.
"""
import sys

import pandas as pd


def load(path):
    df = pd.read_csv(path, dtype=str)
    return df.set_index(df.columns[0])[df.columns[1]].str.split()


a, b = (load(p) for p in sys.argv[1:3])
assert sorted(a.index) == sorted(b.index), "the two files do not cover the same queries"
same_order = sum(a[q] == b[q] for q in a.index)
same_set = sum(set(a[q]) == set(b[q]) for q in a.index)
overlap = sum(len(set(a[q]) & set(b[q])) for q in a.index) / len(a)
print(f"queries: {len(a)}")
print(f"same ten items, same order: {same_order}")
print(f"same ten items, any order:  {same_set}")
print(f"mean overlap of the top 10: {overlap:.2f} of 10")
sys.exit(0 if same_order == len(a) else 1)
