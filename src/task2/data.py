"""Loaders for the Task 2 (text -> video) data in data/video/."""
import pandas as pd

from src.common.eval import load_video_answers
from src.common.paths import DATA

VIDEO = DATA / "video"


def load_queries(split):
    """split: "train", "dev" or "test" -> DataFrame with query_id, query (and answer if labelled)."""
    return pd.read_json(VIDEO / "queries" / f"{split}.jsonl", lines=True)


def load_video_ids():
    return (VIDEO / "video_ids.txt").read_text().split()


def load_answers(split):
    return load_video_answers(VIDEO / "queries" / f"{split}.jsonl")


def video_dir():
    """Folder holding the .mp4 files. Unzipping the challenge archive into videos/
    nests it as videos/videos/, so both layouts are accepted."""
    nested = VIDEO / "videos" / "videos"
    return nested if nested.is_dir() else VIDEO / "videos"


def video_path(video_id):
    return video_dir() / f"{video_id}.mp4"
