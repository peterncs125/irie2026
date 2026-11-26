"""Run one experiment from a YAML config, score it, and log everything.

    uv run python -m src.run configs/audio_random.yaml
    uv run python -m src.run configs/audio_fusion.yaml --set ltr.C=0.1 --set name=fusion_c01

Writes runs/<timestamp>_<name>/ with:
    config.yaml      the exact config used
    scores.json      mean score per labelled split
    per_query.csv    score of every labelled query (for error analysis)
    submission.csv   test rankings in the competition format
    <split>_ranking.csv  top-10 rankings of each labelled split, same format (error analysis)
and appends one row to runs/summary.csv so all runs can be compared in one table.
"""
import argparse
import json
import time

import pandas as pd
import yaml

from src.common.eval import evaluate
from src.common.paths import RUNS

# Per task: pipeline module, metric, labelled splits to score, submission id column.
TASKS = {
    "audio": dict(metric="ndcg@10", labelled=["train"], id_col="sound_ids"),
    "video": dict(metric="mrr@10", labelled=["train", "dev"], id_col="video_ids"),
}


def load_labels(task, split):
    if task == "audio":
        from src.task1.data import load_qrels
        return load_qrels()  # only the train split has qrels
    from src.task2.data import load_answers
    return load_answers(split)


def run_pipeline(cfg):
    if cfg["task"] == "audio":
        from src.task1.pipeline import run
    else:
        from src.task2.pipeline import run
    return run(cfg)


def apply_override(cfg, item):
    """Set one "dotted.key=value" override in cfg; value is parsed as YAML (0.5 -> float)."""
    key, value = item.split("=", 1)
    *parents, last = key.split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = yaml.safe_load(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set adapter.lam=3 (repeatable)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for item in args.set:
        apply_override(cfg, item)
    run_experiment(cfg)


def run_experiment(cfg):
    """Run one config end to end, log it under runs/, and return the run folder."""
    task = TASKS[cfg["task"]]

    rankings = run_pipeline(cfg)

    scores, per_query_rows = {}, []
    for split in task["labelled"]:
        mean, per_query = evaluate(rankings[split], load_labels(cfg["task"], split), task["metric"])
        scores[split] = mean
        per_query_rows += [dict(split=split, query_id=q, score=s) for q, s in per_query.items()]
        print(f"{split:5s} {task['metric']} = {mean:.4f}  ({len(per_query)} queries)")

    out = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_{cfg['name']}"
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "scores.json").write_text(json.dumps(scores, indent=2))
    pd.DataFrame(per_query_rows).to_csv(out / "per_query.csv", index=False)
    for split, filename in [("test", "submission.csv")] + [(s, f"{s}_ranking.csv") for s in task["labelled"]]:
        pd.DataFrame(
            [(q, " ".join(ids[:10])) for q, ids in rankings[split].items()],
            columns=["query_id", task["id_col"]],
        ).to_csv(out / filename, index=False)

    summary = RUNS / "summary.csv"
    row = dict(run=out.name, task=cfg["task"], metric=task["metric"],
               # Fixed columns so rows from both tasks line up; audio has no dev split.
               train_score=round(scores["train"], 4),
               dev_score=round(scores["dev"], 4) if "dev" in scores else None,
               config=json.dumps(cfg, sort_keys=True))
    pd.DataFrame([row]).to_csv(summary, mode="a", header=not summary.exists(), index=False)
    print(f"saved to {out}")
    return out


if __name__ == "__main__":
    main()
