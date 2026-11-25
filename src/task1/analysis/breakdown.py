"""Break a Task 1 run's train score down by query type.

    uv run python -m src.task1.analysis.breakdown runs/<run1> [runs/<run2> ...]

"clear" queries neither mention a film/game/show/song nor contain a link; they show how
well a model matches a usable description. The other groups need outside knowledge.
"""
import argparse

import pandas as pd

from src.task1 import data

MEDIA = r"\b(?:movie|film|game|show|series|song|trailer|cartoon|anime|episode)s?\b"


def query_groups():
    q = data.load_queries("train").set_index("query_id")
    text = (q.title + ". " + q["query"]).str.lower()
    media, link = text.str.contains(MEDIA), text.str.contains(r"http|www\.")
    return pd.DataFrame({"all": True, "clear": ~media & ~link, "mentions media": media, "has link": link})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    groups = query_groups()
    rows = {}
    for run in ap.parse_args().runs:
        score = pd.read_csv(f"{run}/per_query.csv").set_index("query_id").score
        rows[run.rstrip("/").split("/")[-1]] = {g: score[groups[g]].mean() for g in groups}
    table = pd.DataFrame(rows).T.round(3)
    table.columns = [f"{g} ({int(groups[g].sum())})" for g in groups]
    print(table.to_string())


if __name__ == "__main__":
    main()
