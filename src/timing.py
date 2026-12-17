"""Measure the compute cost of both systems: offline indexing time and per-query latency.

    uv run python -m src.timing                                   # all four parts
    uv run python -m src.timing --parts t2_query --n-queries 5    # one part

Parts:
    t1_offline  Task 1: the 3 audio-text models and the 2 audio captioners on a random sample of
                clips. Embedding is extrapolated to the corpus by audio length, captioning by the
                number of 30 s segments, the unit each one's cost grows with.
    t1_query    Task 1: one new query: LLM rewrite, then text embeddings, scoring every clip
                and combining the 14 scores.
    t2_offline  Task 2: Whisper transcripts and SigLIP 2 frame embeddings on a random sample of
                videos, extrapolated by video count.
    t2_query    Task 2: one new query: stage 1 (text embeddings, scoring, fusion, top 20) and
                stage 2 (decoding and re-ranking the top 20).

Nothing is written to cache/: models run on the sampled items and the outputs are discarded.
Corpus-side indexes (clip/video embeddings, caption and transcript embeddings) are loaded from
cache/ once before the query parts, as a deployed system would keep them in memory.
Model loading is timed separately and is not part of the per-item times; each step first runs
once on its first item to warm up (CUDA kernels, file cache). Queries are test queries, so no
step has learned from them. The GPU is shared: run while it is otherwise idle.
Output: a table on screen and in runs/<time>_timing/timing.csv.
"""
import argparse
import gc
import time

import numpy as np
import pandas as pd
import torch

from src.common.device import pick_device
from src.common.paths import RUNS
from src.common.text_embed import DEFAULT_EMBEDDER, _embedder, cached_embed

PARTS = ["t1_offline", "t1_query", "t2_offline", "t2_query"]
AUDIO_TAGS = ["clap_fusion_w10", "clap_msa_w10", "peav_large_w30"]
# (model, segments per forward pass) as in scripts/setup.sh
AUDIO_CAPTIONERS = [("Qwen/Qwen2-Audio-7B-Instruct", 2), ("nvidia/audio-flamingo-3-hf", 1)]
AUDIO_CAPTION_TAGS = ["Qwen2-Audio-7B-Instruct_v1", "audio-flamingo-3-hf_v1"]
REWRITE_TAG = "Qwen2.5-7B-Instruct_v2"
WHISPER = "large-v3"
VIDEO_CAPTION_TAG = "Qwen3-VL-4B-Instruct_v1"
# Stage-1 weights of the final Task 2 system as tuned on train; latency does not depend on them.
VIDEO_WEIGHTS = {"frames": 1.0, "transcript": 0.2, "caption": 1.0}
SHORTLIST = 20

rows = []


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load(fn):
    """(fn(), seconds it took)."""
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def clock(fn, items):
    """Seconds per item of fn(item) over all items, after one untimed warm-up call on the first."""
    fn(items[0])
    out = []
    for x in items:
        t = time.perf_counter()
        fn(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t)
    return np.array(out)


def report(part, step, load_s, secs, unit, sample_units=None, corpus_units=None):
    """One table row; if units are given, the corpus time is extrapolated from the sample."""
    row = {"part": part, "step": step, "load s": round(load_s, 1), "n": len(secs), "unit": unit,
           "mean s": round(float(secs.mean()), 3), "median s": round(float(np.median(secs)), 3),
           "max s": round(float(secs.max()), 3)}
    if sample_units:
        row["corpus h (est.)"] = round(float(secs.sum()) / sample_units * corpus_units / 3600, 2)
    rows.append(row)
    print(row, flush=True)


def zscore_rows(s):
    return (s - s.mean(axis=1, keepdims=True)) / s.std(axis=1, keepdims=True)


# --- Task 1 --------------------------------------------------------------------------------------

def t1_offline(n, seed):
    import librosa

    from src.task1 import data
    from src.task1.experts.audio_models import MODELS
    from src.task1.experts.caption_audio import CAPTIONERS, SEG_S, SR, segment_starts
    from src.task1.experts.embed_audio import embed_clip

    corpus = data.load_corpus()
    sample = corpus.sample(n, random_state=seed)
    for tag in AUDIO_TAGS:
        model, load_s = load(MODELS[tag])
        secs = clock(lambda s: embed_clip(model, data.audio_path(s)), sample.sound_id.tolist())
        report("t1_offline", f"embed audio {tag}", load_s, secs, "clip",
               sample.duration_s.sum(), corpus.duration_s.sum())
        del model
        free()

    # Each item is one clip with all its 30 s segments, captioned in batches as in caption_audio.py.
    n_segments = lambda d: len(segment_starts(d))  # noqa: E731
    for name, batch in AUDIO_CAPTIONERS:
        model, load_s = load(lambda: CAPTIONERS[name](name))

        def caption_clip(row):
            waves = [librosa.load(data.audio_path(row.sound_id), sr=SR, mono=True, offset=st, duration=SEG_S)[0]
                     for st in segment_starts(row.duration_s)]
            waves = [w if len(w) else np.zeros(SR, dtype=np.float32) for w in waves]
            for i in range(0, len(waves), batch):
                model.caption(waves[i:i + batch])

        secs = clock(caption_clip, list(sample.itertuples()))
        report("t1_offline", f"caption {name.split('/')[-1]}", load_s, secs, "clip",
               sample.duration_s.map(n_segments).sum(), corpus.duration_s.map(n_segments).sum())
        del model
        free()


def t1_query(n_queries):
    from src.task1 import data
    from src.task1.experts.audio_models import MODELS
    from src.task1.experts.caption_audio import load_captions
    from src.task1.experts.caption_index import embed_clip_docs, post_text
    from src.task1.experts.embed_audio import load_window_embeddings
    from src.task1.experts.rank import ClipIndex
    from src.task1.query.llm import generate, load_chat_model
    from src.task1.query.rewrite import DEFAULT_MODEL, MAX_CAPTIONS, PROMPT, parse_captions
    from src.task1.query.text import query_pieces

    queries = list(data.load_queries("test").head(n_queries).itertuples())

    # Step 1: LLM rewrite, one query at a time (greedy, up to 200 new tokens as in rewrite.py).
    (tok, llm), load_s = load(lambda: load_chat_model(DEFAULT_MODEL))
    rewrites = {}

    def rewrite(r):
        text = generate(tok, llm, [PROMPT.format(title=r.title, query=r.query, max_captions=MAX_CAPTIONS)],
                        max_new_tokens=200)[0]
        rewrites[r.query_id] = parse_captions(text) or [r.title]

    report("t1_query", "LLM rewrite", load_s, clock(rewrite, queries), "query")
    del tok, llm
    free()

    # Step 2: text embeddings, scores against every clip and the combination of the 14 scores.
    clip_ids = data.load_corpus().sound_id.tolist()
    log_dur = np.log1p(data.load_corpus().duration_s.to_numpy())
    t = time.perf_counter()
    models = {tag: MODELS[tag]() for tag in AUDIO_TAGS}
    bge = _embedder(DEFAULT_EMBEDDER)
    load_s = time.perf_counter() - t
    indexes = {tag: ClipIndex(load_window_embeddings(clip_ids, tag)) for tag in AUDIO_TAGS}
    cap_docs = [embed_clip_docs(load_captions(clip_ids, tag), tag) for tag in AUDIO_CAPTION_TAGS]

    def score(r):
        rw, feats = rewrites[r.query_id], []
        for tag, m in models.items():
            idx = indexes[tag]
            e_rw = m.embed_text(query_pieces(r.title, r.query, "rewrite", rw))
            e_rwp = m.embed_text(query_pieces(r.title, r.query, "rewrite+title_query", rw))
            feats += [idx.clip_scores(e_rw), idx.clip_scores(e_rwp),
                      # the adapter feature scores one moved query vector; same cost as this
                      idx.clip_scores(e_rwp.mean(axis=0, keepdims=True))]
        e = bge.encode([post_text(r.title, r.query), " ".join(rw)], normalize_embeddings=True)
        for docs in cap_docs:
            feats += [docs @ e[0], docs @ e[1]]
        x = zscore_rows(np.stack(feats + [log_dur]))
        np.argsort(-(np.ones(len(x)) @ x))[:10]  # the combiner is a weighted sum of the scores

    report("t1_query", "embed + score + combine", load_s, clock(score, queries), "query")
    del models, bge
    free()


# --- Task 2 --------------------------------------------------------------------------------------

def t2_offline(n, seed):
    from src.task2 import data
    from src.task2.experts.frames import Siglip, sample_frames
    from src.task2.experts.transcribe import _preload_cublas12

    from faster_whisper import WhisperModel

    video_ids = data.load_video_ids()
    sample = list(np.random.default_rng(seed).choice(video_ids, n, replace=False))
    paths = [data.video_path(v) for v in sample]

    device = pick_device()
    if device == "cuda":
        _preload_cublas12()
    model, load_s = load(lambda: WhisperModel(WHISPER, device=device,
                                              compute_type="float16" if device == "cuda" else "int8"))
    # The settings of transcribe.py; the generator runs the decoding when consumed.
    secs = clock(lambda p: list(model.transcribe(str(p), vad_filter=True, beam_size=5)[0]), paths)
    report("t2_offline", f"Whisper {WHISPER} transcript", load_s, secs, "video", n, len(video_ids))
    del model
    free()

    model, load_s = load(Siglip)
    decoded = {}

    def decode(p):
        decoded[p] = sample_frames(p)

    secs_decode = clock(decode, paths)
    secs_embed = clock(lambda p: model.images(decoded[p]), paths)
    # frames.py decodes on 4 CPU threads while the GPU embeds, so the real run is faster than
    # the sum; both parts are reported.
    report("t2_offline", "decode 16 frames (1 thread)", 0.0, secs_decode, "video", n, len(video_ids))
    report("t2_offline", "SigLIP 2 embed 16 frames", load_s, secs_embed, "video", n, len(video_ids))
    del model
    free()


def t2_query(n_queries):
    from src.task2 import data
    from src.task2.experts.caption_video import load_captions
    from src.task2.experts.frames import N_FRAMES, Siglip, decode_frames, load_frames
    from src.task2.experts.transcribe import load_transcripts
    from src.task2.experts.transcript_index import MIN_CHARS
    from src.task2.ranking.rerank import DEFAULT_MODEL, Reranker

    video_ids = data.load_video_ids()
    queries = data.load_queries("test").head(n_queries)["query"].tolist()

    # Stage 1. The corpus side is loaded once; per query: 2 text embeddings, 3 score vectors,
    # z-scores, weighted sum, top 20.
    t = time.perf_counter()
    siglip = Siglip()
    bge = _embedder(DEFAULT_EMBEDDER)
    load_s = time.perf_counter() - t
    frames = load_frames(video_ids)
    name = DEFAULT_EMBEDDER.split("/")[-1]
    texts = {v: rec["text"].strip() for v, rec in load_transcripts(video_ids, WHISPER).items()}
    speech = np.array([len(texts[v]) >= MIN_CHARS for v in video_ids])
    tr_docs = cached_embed(f"{name}_transcripts_{WHISPER}",
                           {v: texts[v] for v in np.array(video_ids)[speech]})
    cap_docs = cached_embed(f"{name}_video_captions_{VIDEO_CAPTION_TAG}",
                            load_captions(video_ids, VIDEO_CAPTION_TAG))
    shortlist = {}

    def stage1(q):
        f = np.einsum("d,vfd->vf", siglip.texts([q])[0], frames).max(axis=1)
        e = bge.encode([q], normalize_embeddings=True)[0]
        tr = np.zeros(len(video_ids))  # no speech: 0 after z-scoring, as in fusion.py
        tr[speech] = zscore_rows((tr_docs @ e)[None])[0]
        fused = (VIDEO_WEIGHTS["frames"] * zscore_rows(f[None])[0] + VIDEO_WEIGHTS["transcript"] * tr
                 + VIDEO_WEIGHTS["caption"] * zscore_rows((cap_docs @ e)[None])[0])
        shortlist[q] = [video_ids[i] for i in np.argsort(-fused)[:SHORTLIST]]

    report("t2_query", "stage 1 (embed + score + fuse)", load_s, clock(stage1, queries), "query")
    del siglip, bge, frames
    free()

    # Stage 2: each of the top 20 is decoded and judged by the VLM, one at a time.
    model, load_s = load(lambda: Reranker(DEFAULT_MODEL))

    def stage2(q):
        for v in shortlist[q]:
            model.p_yes(*decode_frames(data.video_path(v), N_FRAMES), q)

    report("t2_query", f"stage 2 (decode + re-rank top {SHORTLIST})", load_s, clock(stage2, queries), "query")
    del model
    free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=PARTS, choices=PARTS)
    ap.add_argument("--n", type=int, default=30, help="clips / videos in each offline sample")
    ap.add_argument("--n-queries", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = pick_device()
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none"
    print(f"device: {device}, GPU: {gpu}")
    if device != "cuda":
        print("warning: no usable GPU, the times will not match the reported setup")
    for part in args.parts:
        if part == "t1_offline":
            t1_offline(args.n, args.seed)
        elif part == "t1_query":
            t1_query(args.n_queries)
        elif part == "t2_offline":
            t2_offline(args.n, args.seed)
        elif part == "t2_query":
            t2_query(args.n_queries)

    table = pd.DataFrame(rows)
    print(f"\nGPU: {gpu}\n" + table.to_string(index=False))
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_timing"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "timing.csv", index=False)
    print(f"saved {out / 'timing.csv'}")


if __name__ == "__main__":
    main()
