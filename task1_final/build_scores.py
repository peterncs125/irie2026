"""Write the 14 scores of the Task 1 system as one table per rewriter: cache/scores/base_<rewriter>.npz.

    uv run python -m task1_final.build_scores

The fine-tuning and re-ranking steps (task1_final/lora_ft.py, task1_final/ce_rerank.py) read these tables instead of
recomputing every score. One table holds, for every (query, clip) pair, the scores listed in
configs/audio_final.yaml, for the training and the test queries. A rewriter is included when its rewrites
and its text embeddings for the three audio-text models are cached (scripts/setup.sh for the 7B rewriter,
task1_final/four_rewriters.py for the three larger ones). Existing tables are kept as they are.
"""
import pickle

import numpy as np
import yaml

from src.common.paths import CACHE, ROOT
from src.task1 import data
from src.task1.learning.features import FeatureBuilder

STORE = CACHE / "scores"
STORE.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW7 = cfg["rewrite_tag"]
BASE = list(cfg["features"])
AUDIO_TAGS = sorted({n.split("@")[1] for n in BASE if "@" in n})
BIG = {"Qwen4_Q8_v2": "lab", "Qwen38_Q8_v2": "dense", "MuseGlimmer15_30B_Q8_low_v2": "glimmer"}

clip_ids = data.load_corpus().sound_id.tolist()
Q = {s: data.load_queries(s) for s in ("train", "test")}
train_ids, test_ids = Q["train"].query_id.tolist(), Q["test"].query_id.tolist()
all_ids = train_ids + test_ids


def ready(rw):
    for t in AUDIO_TAGS:
        f = CACHE / "text" / f"{t}_rewrite+title_query_{rw}.pkl"
        if not f.exists() or not all(q in pickle.loads(f.read_bytes()) for q in all_ids):
            return False
    return (CACHE / "text" / "rewrites" / f"{rw}.json").exists()


done = []
for rw in [RW7] + [r for r in BIG if ready(r)]:
    name = "base_" + ("7b" if rw == RW7 else BIG[rw])
    if (STORE / f"{name}.npz").exists():
        print(f"[scores] {name}: already there, kept", flush=True)
    else:
        b = FeatureBuilder(dict(cfg, rewrite_tag=rw))
        f = {s: b.build(Q[s], BASE) for s in ("train", "test")}
        np.savez(STORE / f"{name}.npz", names=np.array(BASE), clip_ids=np.array([str(c) for c in clip_ids]),
                 train_ids=np.array([str(q) for q in train_ids]), test_ids=np.array([str(q) for q in test_ids]),
                 train=np.stack([f["train"][n] for n in BASE]).astype(np.float32),
                 test=np.stack([f["test"][n] for n in BASE]).astype(np.float32))
        print(f"[scores] {name}: written", flush=True)
    done.append(name)
print(f"[scores] rewriters with a table: {len(done)} ({', '.join(done)})")
if len(done) < 4:
    print("[scores] fewer than four rewriters are cached; the final submissions average four rankers "
          "(run task1_final/four_rewriters.py first).")
