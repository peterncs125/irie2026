"""Shared filesystem locations, relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # src/common/paths.py -> repository root
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RUNS = ROOT / "runs"
