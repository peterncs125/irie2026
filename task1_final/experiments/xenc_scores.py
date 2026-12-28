"""An audio LLM judges each (post, candidate clip) pair: "would this clip answer the request?"

    uv run python xenc_scores.py <OEA repo dir> <cands.json> <out.json> [--limit N]

For every query in cands.json ({query_id: [50 sound_ids]}, written by exp2.py) the model
(Qwen2.5-Omni-7B, the Thinker without any fine-tuning) reads the post, the 7B rewrite and 30 s of
the clip, and the score is log P("yes") - log P("no") for its next word. The 30 s are the window
of the clip that the OEA model finds closest to the post. Nothing is trained here; exp2.py lets
the ranker learn from the training labels how much to trust this score.
Resumable: finished queries are kept in <out.json>.
"""
import argparse
import functools
import json
import pickle
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch

from oea_embed import load_thinker
from src.common.paths import CACHE
from src.task1 import data
from src.task1.query.text import clean

BASE = "Qwen/Qwen2.5-Omni-7B"
OEA_TAG = "oea_qwen7b_cl_w30"
REWRITE_TAG = "Qwen2.5-7B-Instruct_v2"
SR, WINDOW_S = 16000, 30
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
          "auditory and visual inputs, as well as generating text and speech.")
QUESTION = ("A person posted this request for a sound on a forum:\n\n{post}\n\n"
            "A short description of the sound they may want: {rewrite}\n\n"
            "Listen to the audio clip. Would this clip be an acceptable answer to the request? "
            "Answer with one word: yes or no.")


def build_judge(oea_dir, device="cuda"):
    """Returns judge(question_text, wave) -> log P(yes) - log P(no), using the OEA repository's input code."""
    sys.path.insert(0, str(oea_dir))
    import AudioRetrieval.models.omni_embed_adapter as oea

    class ThinkerOnly:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return load_thinker(path, **kwargs)[0]

    oea.AutoModel = ThinkerOnly
    adapter = oea.OmniEmbedAdapter(repo_id=BASE, device=device)
    tok = adapter.processor.tokenizer

    def first_ids(words):
        ids = {tok.encode(w, add_special_tokens=False)[0] for w in words}
        return torch.tensor(sorted(ids), device=adapter.device)

    yes, no = first_ids(["yes", "Yes", " yes", " Yes", "YES"]), first_ids(["no", "No", " no", " No", "NO"])
    if set(yes.tolist()) & set(no.tolist()):
        raise RuntimeError("the tokenizer does not separate yes from no")
    print(f"yes tokens {yes.tolist()}, no tokens {no.tolist()}", flush=True)

    @torch.inference_mode()
    def judge(question, wave):
        conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "audio", "audio": "clip"}, {"type": "text", "text": question}]}]
        with adapter._suppress_qwen_system_warning():
            chat = adapter.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        batch = adapter._prepare_batch(oea._BatchInputs(text=[chat], audio_arrays=[np.asarray(wave, dtype=np.float32)]),
                                       text_kwargs={"truncation": True, "padding": True, "max_length": 32768})
        logits = adapter.model(**batch, use_cache=False, return_dict=True).logits[0, -1].float()
        return float(torch.logsumexp(logits[yes], 0) - torch.logsumexp(logits[no], 0))

    return judge


@functools.lru_cache(maxsize=1200)
def segment(sound_id, window):
    wave, _ = librosa.load(data.audio_path(sound_id), sr=SR, mono=True, offset=window * WINDOW_S, duration=WINDOW_S)
    if len(wave) < SR:
        wave = np.pad(wave, (0, SR - len(wave)))
    return wave


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("oea_dir")
    ap.add_argument("cands")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, help="only the first N queries (smoke test)")
    args = ap.parse_args(argv)

    cands = json.loads(Path(args.cands).read_text())
    out_path = Path(args.out)
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    import pandas as pd
    queries = pd.concat([data.load_queries("train"), data.load_queries("test")], ignore_index=True)
    queries = queries[queries.query_id.isin(cands)]
    rewrites = json.loads((CACHE / "text" / "rewrites" / f"{REWRITE_TAG}.json").read_text())
    qvec = pickle.loads((CACHE / "text" / f"{OEA_TAG}_title_query.pkl").read_bytes())
    todo = [r for r in queries.itertuples() if set(cands[r.query_id]) - set(done.get(r.query_id, {}))][: args.limit]
    print(f"{len(queries) - len(todo)} queries done, {len(todo)} to judge, {len(cands[queries.query_id.iloc[0]])} clips each", flush=True)
    if not todo:
        return

    judge = build_judge(args.oea_dir)
    t0, pairs = time.perf_counter(), 0
    for n, r in enumerate(todo, 1):
        v = rewrites.get(r.query_id) or []
        v = v.get("captions") if isinstance(v, dict) else v
        rewrite = "; ".join([v] if isinstance(v, str) else list(v or [])) or clean(r.title)
        question = QUESTION.format(post=clean(f"{r.title}. {r.query}")[:1500], rewrite=rewrite[:400])
        scores = dict(done.get(r.query_id, {}))
        for s in cands[r.query_id]:
            if s in scores:
                continue
            windows = np.load(CACHE / "audio" / OEA_TAG / f"{s}.npy")
            scores[s] = judge(question, segment(s, int(np.argmax(windows @ qvec[r.query_id][0]))))
            pairs += 1
        done[r.query_id] = scores
        if n % 10 == 0 or n == len(todo):
            tmp = out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(done))
            tmp.replace(out_path)
            el = time.perf_counter() - t0
            print(f"  {n}/{len(todo)} queries, {pairs} pairs, {el / 60:.1f} min ({el / max(pairs, 1):.2f} s per pair), "
                  f"about {el / n * (len(todo) - n) / 60:.0f} min left", flush=True)
    print("DONE", json.dumps(dict(queries=len(done), pairs=pairs, seconds=round(time.perf_counter() - t0, 1),
                                  gpu_gib_peak=round(torch.cuda.max_memory_allocated() / 2**30, 1)
                                  if torch.cuda.is_available() else None)), flush=True)


if __name__ == "__main__":
    main()
