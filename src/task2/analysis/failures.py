"""Show the labelled queries the final system gets wrong, with what each expert saw.

    uv run python -m src.task2.analysis.failures configs/video_final.yaml
    uv run python -m src.task2.analysis.failures configs/video_final.yaml --split train --min-rank 5

For every query whose answer is ranked at --min-rank or lower, prints the answer's rank after
re-ranking and after stage 1, its rank under each expert alone, the re-ranker's P(Yes) for the
answer and for the wrongly top-ranked video, and the caption, transcript and length of both
videos. Needs the cached experts and re-ranker scores of the config (scripts/video_final.sh).
"""
import argparse

import numpy as np
import yaml

from src.task2 import data
from src.task2.analysis.recall import answer_ranks
from src.task2.experts.caption_video import load_captions
from src.task2.experts.transcribe import load_transcripts
from src.task2.pipeline import expert_scores, fused_scores
from src.task2.ranking.rerank import DEFAULT_MODEL, load_rerank, rerank_scores, rerank_tag

TEXT_CHARS = 400  # long captions and transcripts are cut to keep the report readable


def duration_s(video_id):
    import av
    with av.open(str(data.video_path(video_id))) as c:
        return c.duration / av.time_base if c.duration else float("nan")


def short(text):
    text = " ".join(text.split())
    return text if len(text) <= TEXT_CHARS else text[:TEXT_CHARS] + " ..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="a config with method: rerank")
    ap.add_argument("--split", default="dev", choices=["train", "dev"])
    ap.add_argument("--min-rank", type=int, default=2, help="show queries whose answer ranks this low or lower")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    split, video_ids = args.split, data.load_video_ids()
    queries = data.load_queries(split)
    qids, answers = queries.query_id.tolist(), data.load_answers(split)

    fused = fused_scores(cfg, video_ids)[split]
    p_yes = load_rerank(qids, rerank_tag(cfg["rerank"].get("model", DEFAULT_MODEL)))
    final = rerank_scores(fused, video_ids, qids, p_yes, cfg["rerank"]["top_k"])
    ranks = {"final": answer_ranks(final, video_ids, qids, answers),
             "stage 1": answer_ranks(fused, video_ids, qids, answers)}
    for name in cfg["experts"]:
        s = np.nan_to_num(expert_scores(name, queries, video_ids, cfg), nan=-np.inf)  # no speech ranks last
        ranks[name] = answer_ranks(s, video_ids, qids, answers)

    captions = load_captions(video_ids, cfg["caption_tag"])
    transcripts = load_transcripts(video_ids, cfg["whisper_model"])
    wrong = [i for i in np.argsort(-ranks["final"]) if ranks["final"][i] >= args.min_rank]
    print(f"{len(wrong)} of {len(qids)} {split} queries have the answer at rank {args.min_rank} or lower\n")

    for i in wrong:
        q, ans = qids[i], answers[qids[i]]
        top1 = video_ids[int(np.argmax(final[i]))]
        print("=" * 100)
        print(f"{q}: {queries['query'][i]}")
        print("answer rank: " + ", ".join(f"{k} {int(r[i])}" for k, r in ranks.items()))
        for label, v in (("ANSWER", ans), ("RANKED FIRST", top1)):
            t = transcripts[v]
            p = p_yes[q].get(v)
            print(f"\n  {label} {v}  ({duration_s(v):.0f} s, P(Yes) "
                  f"{'not in shortlist' if p is None else f'{p:.3f}'})")
            print(f"    caption:    {short(captions[v])}")
            print(f"    transcript: [{t['language']}] {short(t['text']) or '(no speech)'}")
        print()


if __name__ == "__main__":
    main()
