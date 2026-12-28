"""Embed every clip and every query text with Omni-Embed-Audio (OEA, ACL 2026), an audio-text
retrieval encoder built on a multimodal LLM (Qwen2.5-Omni-7B + LoRA + projection heads).

    uv run python oea_embed.py <path to a clone of github.com/JudeJiwoo/Omni-Embed-Audio>

Writes caches in the formats the Task 1 pipeline already reads, under a new audio tag, so the
existing feature code (features.py) can use the model without loading it:
    cache/audio/<tag>/<sound_id>.npy                (n_windows, 512), 30 s windows at 16 kHz
    cache/text/<tag>_title_query.pkl                {query_id: (1, 512)}       the whole post
    cache/text/<tag>_rewrite_<rw>.pkl               {query_id: (n_lines, 512)} the LLM rewrite
    cache/text/<tag>_rewrite+title_query_<rw>.pkl   both
and two extra ones for text-to-text matching against the clip captions:
    cache/text/<tag>_capdocs_<caption tag>.pkl      {sound_id: (512,)}
    cache/text/<tag>_joinrw_<rw>.pkl                {query_id: (512,)}
Everything is resumable. Before the corpus is embedded, the model is checked on the five
Clotho clips that ship with the OEA repository: each caption must retrieve its own clip.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch

from src.common.paths import CACHE
from src.task1 import data
from src.task1.query.text import clean, query_pieces

BASE_MODEL = {"OEA-Qwen7B-Cl": "Qwen/Qwen2.5-Omni-7B", "OEA-Qwen7B-AC": "Qwen/Qwen2.5-Omni-7B"}
SR, WINDOW_S, MIN_TAIL_S = 16000, 30, 1
REWRITE_TAGS = ["Qwen2.5-7B-Instruct_v2", "Qwen4_Q8_v2", "Qwen38_Q8_v2", "MuseGlimmer15_30B_Q8_low_v2"]
CAPTION_TAGS = ["Qwen2-Audio-7B-Instruct_v1", "audio-flamingo-3-hf_v1"]
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "qkv", "out_proj"]  # as in the OEA example


class ProjectionHead(torch.nn.Module):
    """Same layers as ProjectionHead in the OEA repository (training/oea/train_omniembed_lora.py)."""

    def __init__(self, input_dim, proj_dim, dropout=0.1):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, proj_dim, bias=False)
        self.dropout = torch.nn.Dropout(dropout)
        self.norm = torch.nn.LayerNorm(proj_dim)

    def forward(self, x):
        return torch.nn.functional.normalize(self.norm(self.dropout(self.linear(x))), p=2, dim=-1)


def load_thinker(path, **kwargs):
    """The text+audio half of Qwen2.5-Omni (no speech generator). Returns (model, loading info)."""
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration
    return Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(path, output_loading_info=True, **kwargs)


class _Missing:
    """Placeholder for non-tensor objects in the checkpoint whose classes do not exist here
    (the file was saved with another Python version; only its tensors are needed)."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


def read_checkpoint(path):
    """Read a torch.save file, replacing objects that cannot be rebuilt here by placeholders."""
    import pickle
    import types
    notes = []
    try:  # 1. tensors only: every other object type found in the file becomes a placeholder
        unsafe = sorted(torch.serialization.get_unsafe_globals_in_checkpoint(path))
        print("non-tensor object types in the checkpoint (replaced by placeholders):", unsafe, flush=True)
        torch.serialization.add_safe_globals([(_Missing, name) for name in unsafe])
        for mmap in (True, False):
            try:
                return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
            except Exception as exc:
                notes.append(f"tensors only, mmap={mmap}: {type(exc).__name__}: {str(exc)[:400]}")
    except Exception as exc:
        notes.append(f"listing object types: {type(exc).__name__}: {str(exc)[:400]}")

    class Tolerant(pickle.Unpickler):  # 2. ordinary unpickling, placeholders for classes that cannot be imported
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except Exception:
                return _Missing

    try:
        return torch.load(path, map_location="cpu", weights_only=False,
                          pickle_module=types.SimpleNamespace(Unpickler=Tolerant, load=pickle.load, __name__="pickle"))
    except Exception as exc:
        notes.append(f"tolerant unpickling: {type(exc).__name__}: {str(exc)[:400]}")
    raise RuntimeError("could not read the checkpoint file:\n  " + "\n  ".join(notes))


def fetch_checkpoint(name):
    """Download the repository's single .pt file (its name differs between checkpoints) and read it."""
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = f"JudeJiwoo/{name}"
    files = [f for f in list_repo_files(repo) if f.endswith(".pt")]
    if len(files) != 1:
        raise RuntimeError(f"expected exactly one .pt file in {repo}, found {files}")
    print(f"checkpoint file: {repo}/{files[0]}", flush=True)
    ckpt = read_checkpoint(hf_hub_download(repo_id=repo, filename=files[0]))
    print("checkpoint keys:", list(ckpt), flush=True)
    return ckpt


def canonical(key):
    """A LoRA weight name without the parts that differ between transformers versions."""
    parts = key.split("base_model.model.")[-1].replace(".default.", ".").split(".")
    while parts and parts[0] in ("model", "thinker", "language_model"):
        parts.pop(0)
    return ".".join(parts)


def load_lora(peft_model, lora_state):
    """Copy the checkpoint's LoRA weights by canonical name; every audio and text LoRA weight must be filled."""
    own = {k: v for k, v in peft_model.state_dict().items() if "lora_" in k}
    by_name = {canonical(k): k for k in own}
    if len(by_name) != len(own):
        raise RuntimeError("two LoRA weights of the model share a canonical name")
    new, unused = {}, []
    for k, v in lora_state.items():
        target = by_name.get(canonical(k))
        if target is not None and tuple(own[target].shape) == tuple(v.shape):
            new[target] = v
        else:
            unused.append(k)
    needed = [k for k in own if not canonical(k).startswith("visual")]
    missing = [k for k in needed if k not in new]
    print(f"LoRA: checkpoint has {len(lora_state)} tensors, model has {len(own)} "
          f"({len(needed)} in the audio and text parts); matched {len(new)}, unused {len(unused)}", flush=True)
    if missing or not needed:
        print("  model weights left empty, e.g.:", missing[:4])
        print("  checkpoint names, e.g.:", list(lora_state)[:4])
        print("  unused checkpoint names, e.g.:", unused[:4])
        raise RuntimeError(f"{len(missing)} audio/text LoRA weights were not found in the checkpoint; "
                           "the embeddings would be wrong, so nothing was computed")
    peft_model.load_state_dict(new, strict=False)


def build_model(oea_dir, ckpt_name, device):
    """Returns (encode_waves(list of 16 kHz arrays) -> (n, 512), encode_texts(list of str) -> (n, 512))."""
    sys.path.insert(0, str(oea_dir))
    import AudioRetrieval.models.omni_embed_adapter as oea
    from peft import LoraConfig, TaskType, get_peft_model

    info = {}

    class ThinkerOnly:  # stands in for AutoModel inside the adapter, so only the Thinker is loaded
        @staticmethod
        def from_pretrained(path, **kwargs):
            model, info["load"] = load_thinker(path, **kwargs)
            return model

    oea.AutoModel = ThinkerOnly
    adapter = oea.OmniEmbedAdapter(repo_id=BASE_MODEL[ckpt_name], device=device,
                                   passage_prefix="passage:", query_prefix="query:")
    missing = list(info.get("load", {}).get("missing_keys", []))
    print(f"base model loaded; weights missing from the download: {len(missing)}", flush=True)
    if len(missing) > 5:
        raise RuntimeError(f"{len(missing)} base weights were not found (e.g. {missing[:3]}); "
                           "this transformers version does not read the checkpoint correctly")

    peft_model = get_peft_model(adapter.get_underlying_model(), LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION, r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=LORA_TARGETS, bias="none"))
    ckpt = fetch_checkpoint(ckpt_name)
    load_lora(peft_model, ckpt["lora_state_dict"])
    adapter.set_underlying_model(peft_model)

    dev = adapter.device
    hidden = peft_model.config.text_config.hidden_size
    audio_head = ProjectionHead(hidden, 512).to(dev).eval()
    text_head = ProjectionHead(hidden, 512).to(dev).eval()
    audio_head.load_state_dict(ckpt["audio_head"])
    text_head.load_state_dict(ckpt["text_head"])

    def project(head, pooled):
        with torch.inference_mode():
            return head(torch.from_numpy(pooled).to(dev)).cpu().float().numpy()

    def encode_waves(waves, batch_size=8):
        out = []
        for i in range(0, len(waves), batch_size):
            chunk = [np.asarray(w, dtype=np.float32) for w in waves[i:i + batch_size]]
            chats = adapter._apply_chat_template(adapter._build_audio_messages(["audio"] * len(chunk),
                                                                                adapter.passage_prefix))
            batch = adapter._prepare_batch(
                oea._BatchInputs(text=chats, audio_arrays=chunk),
                text_kwargs={"truncation": True, "padding": True, "max_length": max(adapter.text_max_length, 32768)})
            out.append(project(audio_head, adapter._encode(batch)))
        return np.concatenate(out).astype(np.float32)

    def encode_texts(texts, batch_size=16):
        return project(text_head, adapter.encode_text(list(texts), batch_size=batch_size)).astype(np.float32)

    return encode_waves, encode_texts


def sanity_check(oea_dir, encode_waves, encode_texts):
    """Each of the five bundled Clotho captions must find its own clip (the OEA repository's own example)."""
    folder = Path(oea_dir) / "examples/data/clotho_samples"
    rows = [json.loads(line) for line in (folder / "captions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    waves = [librosa.load(folder / r["file"], sr=SR, mono=True)[0] for r in rows]
    sim = encode_texts([r["captions"][0] for r in rows]) @ encode_waves(waves).T
    hits = int((sim.argmax(axis=1) == np.arange(len(rows))).sum())
    print("sanity check, caption -> clip similarities (rows: captions, columns: clips):")
    print(np.round(sim, 3))
    print(f"sanity check: {hits}/{len(rows)} captions retrieve their own clip", flush=True)
    if hits < len(rows) - 1:
        raise RuntimeError("the model does not retrieve its own example clips; embeddings would be wrong")


def windows(wave):
    win = WINDOW_S * SR
    pieces = [wave[i:i + win] for i in range(0, len(wave), win)]
    if len(pieces) > 1 and len(pieces[-1]) < MIN_TAIL_S * SR:
        pieces = pieces[:-1]
    # the encoder needs a little audio to produce any token: pad very short pieces to 1 s
    return [np.pad(p, (0, SR - len(p))) if len(p) < SR else p for p in pieces]


def embed_clips(tag, encode_waves, limit=None):
    out = CACHE / "audio" / tag
    out.mkdir(parents=True, exist_ok=True)
    ids = data.load_corpus().sort_values("duration_s").sound_id.tolist()[:limit]
    todo = [s for s in ids if not (out / f"{s}.npy").exists()]
    print(f"clips: {len(ids) - len(todo)} cached, {len(todo)} to embed -> {out}", flush=True)
    t0, n_win = time.perf_counter(), 0
    for i, s in enumerate(todo, 1):
        wave, _ = librosa.load(data.audio_path(s), sr=SR, mono=True)
        if len(wave) == 0:
            wave = np.zeros(SR, dtype=np.float32)
        emb = encode_waves(windows(wave))
        tmp = out / f"{s}.tmp.npy"
        np.save(tmp, emb)
        tmp.rename(out / f"{s}.npy")  # a clip appears only when complete, so a rerun resumes safely
        n_win += len(emb)
        if i % 100 == 0 or i == len(todo):
            el = time.perf_counter() - t0
            print(f"  {i}/{len(todo)} clips, {n_win} windows, {el / 60:.1f} min "
                  f"({el / max(n_win, 1):.2f} s per window incl. decoding)", flush=True)
    return dict(clips=len(todo), windows=n_win, seconds=round(time.perf_counter() - t0, 1))


def load_pkl(path):
    return pickle.loads(path.read_bytes()) if path.exists() else {}


def save_pkl(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(obj))


def embed_texts(tag, encode_texts):
    queries = pd_concat_queries()
    rewrites = {}
    for rw in REWRITE_TAGS:
        p = CACHE / "text" / "rewrites" / f"{rw}.json"
        if p.exists():
            table = json.loads(p.read_text())
            if all(q in table for q in queries.query_id):
                rewrites[rw] = table
    print("rewrites found:", list(rewrites), flush=True)

    def lines(rw, r):
        v = rewrites[rw][r.query_id]
        if isinstance(v, dict):
            v = v.get("captions")
        v = [v] if isinstance(v, str) else [x for x in (v or []) if str(x).strip()]
        return v or [clean(r.title)]

    # every piece of text each cache needs
    plan = {(f"{tag}_title_query", r.query_id): query_pieces(r.title, r.query, "title_query")
            for r in queries.itertuples()}
    joined = {}
    for rw in rewrites:
        for r in queries.itertuples():
            ls = lines(rw, r)
            plan[(f"{tag}_rewrite_{rw}", r.query_id)] = query_pieces(r.title, r.query, "rewrite", ls)
            plan[(f"{tag}_rewrite+title_query_{rw}", r.query_id)] = \
                query_pieces(r.title, r.query, "rewrite+title_query", ls)
            joined[(f"{tag}_joinrw_{rw}", r.query_id)] = " ".join(ls)
    clip_ids = data.load_corpus().sound_id.tolist()
    docs = {}
    for cap in CAPTION_TAGS:
        d = CACHE / "audio" / f"captions_{cap}"
        if all((d / f"{s}.json").exists() for s in clip_ids):
            for s in clip_ids:
                segs = json.loads((d / f"{s}.json").read_text())["segments"]
                docs[(f"{tag}_capdocs_{cap}", s)] = " ".join(c for _, c in segs)
    print("caption sets found:", sorted({k[0] for k in docs}), flush=True)

    caches = {name: load_pkl(CACHE / "text" / f"{name}.pkl")
              for name in {k[0] for k in list(plan) + list(joined) + list(docs)}}
    need = {k: v for k, v in plan.items() if k[1] not in caches[k[0]]}
    need_single = {k: v for k, v in {**joined, **docs}.items() if k[1] not in caches[k[0]]}
    texts = sorted({t for v in need.values() for t in v} | set(need_single.values()))
    print(f"texts: {len(texts)} distinct strings to embed", flush=True)
    t0 = time.perf_counter()
    vec = {}
    for i in range(0, len(texts), 512):
        chunk = texts[i:i + 512]
        vec.update(zip(chunk, encode_texts(chunk)))
        print(f"  {min(i + 512, len(texts))}/{len(texts)} texts, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    for (name, key), pieces in need.items():
        caches[name][key] = np.stack([vec[t] for t in pieces])
    for (name, key), text in need_single.items():
        caches[name][key] = vec[text]
    for name, cache in caches.items():
        save_pkl(CACHE / "text" / f"{name}.pkl", cache)
    return dict(texts=len(texts), seconds=round(time.perf_counter() - t0, 1), caches=sorted(caches))


def pd_concat_queries():
    import pandas as pd
    return pd.concat([data.load_queries("train"), data.load_queries("test")], ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("oea_dir")
    ap.add_argument("--ckpt", default="OEA-Qwen7B-Cl", choices=sorted(BASE_MODEL))
    ap.add_argument("--tag", default="oea_qwen7b_cl_w30")
    ap.add_argument("--limit", type=int, help="only the N shortest clips (smoke test)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    encode_waves, encode_texts = build_model(args.oea_dir, args.ckpt, "cuda")
    load_s = time.perf_counter() - t0
    sanity_check(args.oea_dir, encode_waves, encode_texts)
    clips = embed_clips(args.tag, encode_waves, args.limit)
    texts = embed_texts(args.tag, encode_texts)
    info = dict(tag=args.tag, checkpoint=f"JudeJiwoo/{args.ckpt}", base=BASE_MODEL[args.ckpt],
                window_s=WINDOW_S, sample_rate=SR, load_seconds=round(load_s, 1), clips=clips, texts=texts,
                gpu_gib_peak=round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None)
    (CACHE / f"oea_info_{args.tag}.json").write_text(json.dumps(info, indent=1))
    print("DONE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
