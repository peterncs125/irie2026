"""Boundary checks for the report and offline reranker."""
import csv
import json

import pytest

from scripts import report_rows, replay_rewrite


@pytest.mark.parametrize("error", ["duplicate", "nan", "out_of_range"])
def test_bad_scores(tmp_path, error):
    path = tmp_path / "scores.csv"
    rows = [[f"q{i}", ".2"] for i in range(279)]
    if error == "duplicate":
        rows[-1] = rows[0]
    else:
        rows[-1][1] = "nan" if error == "nan" else "1.01"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([["query_id", "lab"], *rows])
    with pytest.raises(ValueError):
        report_rows.read(path)


@pytest.mark.parametrize("error", ["duplicate", "unknown", "grade", "incomplete"])
def test_bad_judgments(tmp_path, error):
    train = tmp_path / "train"
    train.mkdir()
    (train / "queries.jsonl").write_text("".join(json.dumps({"query_id":i})+"\n"
                                                  for i in map(str, range(279))))
    (tmp_path / "corpus.csv").write_text("sound_id\n"+"\n".join(map(str, range(2239))))
    bad = {"duplicate":"0,0,1", "unknown":"999,0,2", "grade":"0,1,3", "incomplete":"0,2,1"}
    (train / "qrels.csv").write_text("query_id,sound_id,relevance\n0,0,2\n"+bad[error])
    with pytest.raises(ValueError, match="judgment"):
        replay_rewrite.run(tmp_path, tmp_path, tmp_path / "out")
