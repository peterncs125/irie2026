"""Re-rank the top candidates of a fusion run with a vision-language model. Cached, resumable.

    uv run python -m src.task2.rerank configs/video_rerank.yaml            # all splits
    uv run python -m src.task2.rerank configs/video_rerank.yaml --limit 5  # first 5 queries per split

For each query, the top rerank.top_k videos of the fused ranking are shown to Qwen3-VL one at a
time (the same 16 frames as the other experts) together with the query, and the model is asked
whether the video matches. The score is P(Yes) / (P(Yes) + P(No)) at the answer position, from a
single forward pass with no text generated.
Output: cache/video/rerank_<tag>/<query_id>.json = {video_id: p_yes}. Pairs already scored are
skipped, so a run resumes, and a changed candidate list only scores the new pairs.
How the scores are combined with the fused ranking is in `rerank_scores` (used by pipeline.py).
"""
import argparse
import json

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.paths import CACHE
from src.task2 import data
from src.task2.caption_video import Qwen3VL
from src.task2.frames import N_FRAMES, decode_frames

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
PROMPT_VERSION = "v1"  # part of the cache tag; change it whenever PROMPT changes
PROMPT = ('Someone is looking for a short video and describes it like this:\n"{query}"\n'
          "Is this the video they are describing? Answer Yes or No.")
SPLITS = ["train", "dev", "test"]


def rerank_tag(model_name=DEFAULT_MODEL, version=PROMPT_VERSION):
    return f"{model_name.split('/')[-1]}_{version}"


def cache_dir(tag):
    return CACHE / "video" / f"rerank_{tag}"


def candidates(fused, video_ids, query_ids, k):
    """{query_id: top-k video ids of the fused scores, best first}."""
    ids = np.array(video_ids)
    return {q: ids[np.argsort(-row)[:k]].tolist() for q, row in zip(query_ids, fused)}


def load_rerank(query_ids, tag):
    """{query_id: {video_id: p_yes}}; fails if a query has no cached scores."""
    d = cache_dir(tag)
    missing = [q for q in query_ids if not (d / f"{q}.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} queries not re-ranked in {d}; run src.task2.rerank")
    return {q: json.loads((d / f"{q}.json").read_text()) for q in query_ids}


def rerank_scores(fused, video_ids, query_ids, p_yes, k, weight):
    """Final scores: the top-k candidates of `fused` are re-ordered, everything else stays below.

    Within each query's top k, the fused score and the logit of P(Yes) are both standardised
    over the k candidates and added as fused + weight * rerank. Videos outside the top k keep
    their fused order underneath all candidates.
    """
    from src.task2.fusion import zscore
    col = {v: i for i, v in enumerate(video_ids)}
    out = fused - (fused.max() - fused.min() + 1) * 10  # push every video below the candidates
    for qi, q in enumerate(query_ids):
        cand = candidates(fused[qi:qi + 1], video_ids, [q], k)[q]
        cols = [col[v] for v in cand]
        missing = [v for v in cand if v not in p_yes[q]]
        if missing:
            raise KeyError(f"query {q}: {len(missing)} candidates not re-ranked yet; run src.task2.rerank")
        p = np.clip(np.array([p_yes[q][v] for v in cand]), 1e-6, 1 - 1e-6)
        z_fused = zscore(fused[qi, cols][None])[0]
        z_rerank = zscore(np.log(p / (1 - p))[None])[0]
        out[qi, cols] = z_fused + weight * z_rerank
    return out


class Reranker(Qwen3VL):
    def __init__(self, name):
        super().__init__(name)
        tok = self.processor.tokenizer
        self.yes, self.no = (tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No"))

    def p_yes(self, frames, frame_numbers, fps, query):
        inputs = self.inputs(frames, frame_numbers, fps, PROMPT.format(query=query))
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        two = torch.softmax(logits[[self.yes, self.no]], dim=0)
        return float(two[0])


def score_pairs(cfg, splits=SPLITS, limit=None):
    """Score every (query, top-k candidate) pair of `cfg`'s fusion that is not cached yet."""
    from src.task2.pipeline import fused_scores
    rcfg = cfg["rerank"]
    out = cache_dir(rerank_tag(rcfg.get("model", DEFAULT_MODEL)))
    out.mkdir(parents=True, exist_ok=True)
    video_ids = data.load_video_ids()
    fused = fused_scores(dict(cfg), video_ids)

    # Work grouped by video, so each video is decoded once for all the queries it is a
    # candidate for.
    done, queries, by_video = {}, {}, {}
    for split in splits:
        qs = data.load_queries(split)[:limit]
        queries.update(zip(qs.query_id, qs["query"]))
        for q, cand in candidates(fused[split][: len(qs)], video_ids, qs.query_id, rcfg["top_k"]).items():
            path = out / f"{q}.json"
            done[q] = json.loads(path.read_text()) if path.exists() else {}
            for v in cand:
                if v not in done[q]:
                    by_video.setdefault(v, []).append(q)
    n = sum(len(qs) for qs in by_video.values())
    print(f"{n} (query, video) pairs to score over {len(by_video)} videos -> {out}")
    if not n:
        return
    model = Reranker(rcfg.get("model", DEFAULT_MODEL))
    with tqdm(total=n) as bar:
        for v, qids in by_video.items():
            frames, numbers, fps = decode_frames(data.video_path(v), N_FRAMES)
            for q in qids:
                done[q][v] = round(model.p_yes(frames, numbers, fps, queries[q]), 5)
                bar.update()
            for q in set(qids):  # write after each video, so an interruption loses little
                (out / f"{q}.json").write_text(json.dumps(done[q]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="a config with method: rerank")
    ap.add_argument("--limit", type=int, help="only the first N queries of each split")
    args = ap.parse_args()
    score_pairs(yaml.safe_load(open(args.config)), limit=args.limit)


if __name__ == "__main__":
    main()
