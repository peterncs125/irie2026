"""Score groups A and C: every phrase of a query against several vectors of a clip.

    uv run python ac_scores.py

A  each phrase becomes a short sentence ("the sound of <phrase>") and goes through the text half of
   the three audio-text models already in the system; it is compared with every stored window of a
   clip and keeps its best window. Per model: the mean and the minimum over the phrases (6 scores).
C  each phrase and each SENTENCE of a clip's captions become bge-m3 vectors; a phrase keeps its best
   caption sentence. Per captioner: the mean and the minimum over the phrases (4 scores).
Both are done for the phrases from the post and for those from the 7B short description
(kp_make.py). Nothing is trained and no label is read.

Output, one file per group (A_post, A_rw, C_post, C_rw) in cache/scores/<group>.npz:
    names, clip_ids, train_ids, test_ids, train (scores, queries, clips), test (scores, queries, clips)

Also kept, before the phrases of a query are combined, in cache/scores_detail/<A|B|C>.npz:
    phrases     the texts, one per row (which phrases belong to which query: cache/text/phrases_post.json, phrases_rw.json)
    clip_ids    the clips, one per column
    keys        the models (A), "finelap_frame" (B) or the captioners (C)
    <key>           (phrases, clips)  similarity of the phrase with its best window / frame / caption sentence of the clip
    <key>__where    (phrases, clips)  which one that was, counted inside the clip from 0 (A and C only)
B.npz is copied from the table b_scores.py already keeps (cache/finelap/partial.npz).
A score file that exists is never rewritten: the ranker has used it, so it is only compared with the new numbers.
"""
import gc
import json
import re

import numpy as np
import torch
import yaml

from src.common.paths import CACHE, ROOT
from src.common.text_embed import DEFAULT_EMBEDDER, _embedder
from src.task1 import data
from src.task1.experts.caption_audio import load_captions
from src.task1.learning.features import FeatureBuilder
from src.task1.query.text import clean

OUT = CACHE / "scores"
DETAIL = CACHE / "scores_detail"
SOURCES = ("post", "rw")
cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
AUDIO_TAGS = sorted({n.split("@")[1] for n in cfg["features"] if "@" in n})
CAP_TAGS = sorted({n.split(":")[1] for n in cfg["features"] if ":" in n})
clip_ids = data.load_corpus().sound_id.tolist()
Q = {s: data.load_queries(s).query_id.tolist() for s in ("train", "test")}
P = {src: json.loads((CACHE / "text" / f"phrases_{src}.json").read_text()) for src in SOURCES}
PHRASES = sorted({p for src in SOURCES for q in Q["train"] + Q["test"] for p in P[src][q]})
ROW = {p: i for i, p in enumerate(PHRASES)}


def best_per_clip(vectors, matrix, starts):
    """For every text, the best of each clip's rows in `matrix`.

    Returns (values, positions), both (n_texts, n_clips): the similarity, and which row of the clip
    gave it (0 = the clip's first window or caption sentence).
    """
    starts = np.asarray(starts)
    counts = np.diff(np.append(starts, matrix.shape[0]))
    inside = (np.arange(matrix.shape[0]) - np.repeat(starts, counts)).astype(np.int32)
    vals, pos = [], []
    for i in range(0, len(vectors), 256):
        sims = vectors[i:i + 256] @ matrix.T
        best = np.maximum.reduceat(sims, starts, axis=1)
        hit = np.where(sims >= np.repeat(best, counts, axis=1), inside, np.iinfo(np.int32).max)
        vals.append(best)
        pos.append(np.minimum.reduceat(hit, starts, axis=1))
    return np.concatenate(vals).astype(np.float32), np.concatenate(pos).astype(np.int16)


def per_query(best, src, split):
    """mean and minimum over a query's phrases -> two arrays (queries, clips)."""
    rows = [[ROW[p] for p in P[src][q]] for q in Q[split]]
    return np.stack([best[r].mean(axis=0) for r in rows]), np.stack([best[r].min(axis=0) for r in rows])


def save(group, names, parts):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{group}.npz", names=np.array(names), clip_ids=np.array([str(c) for c in clip_ids]),
             train_ids=np.array([str(q) for q in Q["train"]]), test_ids=np.array([str(q) for q in Q["test"]]),
             train=np.stack(parts["train"]).astype(np.float32), test=np.stack(parts["test"]).astype(np.float32))
    print(f"[{group}] saved: {names}", flush=True)


def collect(letter, best_by_key):
    """best_by_key: {model or captioner: (n_phrases, n_clips)} -> one file per phrase source."""
    for src in SOURCES:
        names, parts = [], {"train": [], "test": []}
        for key, best in best_by_key.items():
            names += [f"{key}_mean", f"{key}_min"]
            for split in ("train", "test"):
                parts[split] += list(per_query(best, src, split))
        f = OUT / f"{letter}_{src}.npz"
        if not f.exists():
            save(f"{letter}_{src}", names, parts)
            continue
        old = np.load(f, allow_pickle=False)
        assert [str(n) for n in old["names"]] == names, f"{f.name}: other score names than expected"
        diff = max(float(np.abs(old[s] - np.stack(parts[s]).astype(np.float32)).max()) for s in ("train", "test"))
        print(f"[{letter}_{src}] kept as it was; largest difference from the scores recomputed now: {diff:.1e}", flush=True)


def save_detail(letter, best_by_key, where_by_key, unit):
    """The table before the phrases of a query are combined: one row per phrase, one column per clip."""
    DETAIL.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, best in best_by_key.items():
        arrays[key] = best.astype(np.float32)
        if key in where_by_key:
            arrays[f"{key}__where"] = where_by_key[key].astype(np.int16)
    np.savez_compressed(DETAIL / f"{letter}.npz", phrases=np.array(PHRASES), clip_ids=np.array([str(c) for c in clip_ids]),
                        keys=np.array(list(best_by_key)), unit=np.array(unit), **arrays)
    shape = next(iter(best_by_key.values())).shape
    print(f"[detail {letter}] saved: {len(best_by_key)} tables of {shape[0]} phrases x {shape[1]} clips ({unit})", flush=True)


def detail_b():
    part = CACHE / "finelap" / "partial.npz"
    if (DETAIL / "B.npz").exists():
        print("[detail B] already there", flush=True)
    elif not part.exists() or not np.load(part, allow_pickle=False)["done"].all():
        print("[detail B] FineLAP has not finished, nothing to copy", flush=True)
    else:
        z = np.load(part, allow_pickle=False)
        DETAIL.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(DETAIL / "B.npz", phrases=z["texts"], clip_ids=z["clip_ids"], keys=np.array(["finelap_frame"]),
                            unit=np.array("frame of about 0.16 s; which frame was not kept"),
                            finelap_frame=z["frame"].T.astype(np.float32))
        print(f"[detail B] saved: 1 table of {z['frame'].shape[1]} phrases x {z['frame'].shape[0]} clips", flush=True)


def group_a():
    from src.task1.experts.audio_models import load_audio_model
    builder = FeatureBuilder(cfg)
    sentences = [f"the sound of {p}" for p in PHRASES]
    best, where = {}, {}
    for tag in AUDIO_TAGS:
        encoder = load_audio_model(tag)
        order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
        chunks = {}
        for i in range(0, len(order), 16):
            idx = order[i:i + 16]
            for j, v in zip(idx, encoder.embed_text([sentences[k] for k in idx])):
                chunks[j] = np.asarray(v, dtype=np.float32)
        vec = np.stack([chunks[i] for i in range(len(sentences))])
        index = builder._index(tag)
        best[tag], where[tag] = best_per_clip(vec, index.matrix.astype(np.float32), index.starts)
        print(f"[A] {tag}: {len(sentences)} phrase sentences against {index.matrix.shape[0]} windows", flush=True)
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    save_detail("A", best, where, "window of the clip: 10 s for the CLAP models, 30 s for PE-AV")
    collect("A", best)


def group_c():
    model = _embedder(DEFAULT_EMBEDDER)
    pv = model.encode(PHRASES, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    best, where = {}, {}
    for tag in CAP_TAGS:
        caps = load_captions(clip_ids, tag)
        sents, starts = [], []
        for s in clip_ids:
            parts = [x.strip() for c in caps[s] for x in re.split(r"(?<=[.!?])\s+", clean(c)) if len(x.strip()) > 2]
            starts.append(len(sents))
            sents += parts or [clean(" ".join(caps[s])) or "sound"]
        uniq = sorted(set(sents))
        uv = dict(zip(uniq, model.encode(uniq, batch_size=64, normalize_embeddings=True, show_progress_bar=False)))
        matrix = np.stack([uv[t] for t in sents]).astype(np.float32)
        best[tag], where[tag] = best_per_clip(pv, matrix, np.array(starts))
        print(f"[C] {tag}: {len(PHRASES)} phrases against {len(sents)} caption sentences "
              f"({len(sents) / len(clip_ids):.1f} per clip)", flush=True)
    save_detail("C", best, where, "sentence of the clip's captions")
    collect("C", best)


def main():
    print(f"{len(PHRASES)} different phrases; audio models {AUDIO_TAGS}; captioners {CAP_TAGS}", flush=True)
    for letter, fn in (("A", group_a), ("C", group_c)):
        if all((OUT / f"{letter}_{src}.npz").exists() for src in SOURCES) and (DETAIL / f"{letter}.npz").exists():
            print(f"[{letter}] already there", flush=True)
            continue
        fn()
    detail_b()
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
