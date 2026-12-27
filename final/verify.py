"""Compare two Task 1 submission files: are the top-10 lists the same?

    uv run python -m final.verify <reproduced.csv> <reference.csv>

Prints, over the test queries: how many have the same ten clips in the same order, how many have the same
ten clips in any order, and the mean overlap of the two top-10 lists. Exit code 0 when every query has the
same ten clips in the same order, 1 otherwise. Only file contents are compared; no model is run.
"""
import sys

import pandas as pd

a, b = (pd.read_csv(p, dtype=str).set_index("query_id").sound_ids.str.split() for p in sys.argv[1:3])
assert sorted(a.index) == sorted(b.index), "the two files do not cover the same queries"
same_order = sum(a[q] == b[q] for q in a.index)
same_set = sum(set(a[q]) == set(b[q]) for q in a.index)
overlap = sum(len(set(a[q]) & set(b[q])) for q in a.index) / len(a)
print(f"queries: {len(a)}")
print(f"same ten clips, same order: {same_order}")
print(f"same ten clips, any order:  {same_set}")
print(f"mean overlap of the top 10: {overlap:.2f} of 10")
sys.exit(0 if same_order == len(a) else 1)
