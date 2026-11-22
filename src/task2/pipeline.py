"""Task 2 entry point: config -> rankings for every split."""
from src.random_baseline import rank_random
from src.task2 import data

SPLITS = ["train", "dev", "test"]


def run(cfg):
    """Returns {split: {query_id: [video_ids, best first]}}."""
    method = cfg["method"]
    if method == "random":
        ids = data.load_video_ids()
        return {s: rank_random(data.load_queries(s).query_id, ids, cfg.get("seed", 0)) for s in SPLITS}
    raise ValueError(f"unknown task2 method: {method}")
