"""Random ranking: the floor every real method must beat."""
import numpy as np


def rank_random(query_ids, item_ids, seed):
    rng = np.random.default_rng(seed)
    return {q: list(rng.choice(item_ids, size=10, replace=False)) for q in query_ids}
