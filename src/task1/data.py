"""Loaders for the Task 1 (text -> audio) data in data/audio/."""
import pandas as pd

from src.common.eval import load_audio_qrels
from src.common.paths import DATA

AUDIO = DATA / "audio"


def load_queries(split):
    """split: "train" or "test" -> DataFrame with query_id, title, query."""
    return pd.read_json(AUDIO / split / "queries.jsonl", lines=True)


def load_corpus():
    """DataFrame with sound_id, duration_s, file_sha256 for all 2,239 clips."""
    return pd.read_csv(AUDIO / "corpus.csv")


def load_qrels():
    return load_audio_qrels(AUDIO / "train" / "qrels.csv")


def audio_path(sound_id):
    return AUDIO / "audio" / f"{sound_id}.mp3"
