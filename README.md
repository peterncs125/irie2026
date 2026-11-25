# IR final project: text→audio and text→video retrieval

| task | goal | metric | tuned on |
|---|---|---|---|
| 1 audio | rank 2,239 sound clips for a forum-style request | nDCG@10 | train (279 queries) |
| 2 video | find the one video (of 3,193) an English query describes | MRR@10 | train + dev |

Rules: open-weight models only, no test labels, every external source listed below.

## Setup
1. `uv sync`
2. Get the data from Kaggle (accept each competition's rules on kaggle.com first, and create an API token under Settings → API):
   ```bash
   uv run python -c "
   import kagglehub; kagglehub.login()
   kagglehub.competition_download('irie2026-rwsbench', output_dir='data/audio')
   kagglehub.competition_download('irie-2026-short-video-retrieval-challenge', output_dir='data/video')"
   ```
   Unzip any zip inside its folder.
3. On a GPU machine (~20 GB, RTX 20xx or newer): `bash scripts/setup.sh`.
   It downloads the audio and runs every slow step once (embeddings, captions, rewrites, transcripts); results are cached in `cache/`.

## Run
```bash
bash scripts/audio_final.sh                      # Task 1 final method -> runs/<time>_audio_final/submission.csv
bash scripts/audio_final.sh ablations            # ... plus what each mechanism contributes
uv run python -m src.run configs/<name>.yaml     # any single experiment (add --set key=value to override)
uv run python -m src.significance runs/<a> runs/<b>    # is b really better than a? (paired test)
uv run python -m src.task1.analysis.breakdown runs/<run>  # score on clear requests vs film/game references / links
uv run pytest                                    # unit tests
```
Each run saves its config, scores, rankings and Kaggle `submission.csv` in `runs/<time>_<name>/`, and adds a row to `runs/summary.csv`.

## How Task 1 works
Three mechanisms, combined by a logistic regression (`configs/audio_final.yaml`):

1. **Read the request.** An LLM (Qwen2.5-7B) rewrites the long forum post into a short sound description. Every expert scores both the rewrite and the rewrite + original post.
2. **Several experts.** Three audio–text models (LAION-CLAP, LAION-CLAP music/speech, Meta PE-AV) compare the request with each clip's audio, scoring a clip by its best-matching window. Two audio captioners (Qwen2-Audio, Audio Flamingo 3) describe every clip in words, and bge-m3 matches the post and the rewrite against those descriptions.
3. **Learn from the labelled examples.** Per audio model, an adapter nudges the query towards the audio people accepted for similar requests. The combiner's weights are learned too. Everything learned is evaluated out-of-fold: a train query is never scored by a model that saw its answers.

```
post ──► LLM rewrite ─┐
                      ├─► 3 audio-text models ──(+ adapter each)──┐
clips ── audio ───────┘                                           ├─► 14 scores ─► logistic regression ─► ranking
clips ──► 2 captioners ──► captions ──► bge-m3 text matching ─────┘
```

`src/task1/` is organised by mechanism:

| folder / file | role |
|---|---|
| `pipeline.py` | methods: `random`, `clap` (one audio-text model), `fusion` (the final method) |
| `query/` | mechanism 1, read the request: `rewrite.py` (LLM rewrite), `text.py` (which query text an expert reads) |
| `experts/` | mechanism 2, several experts: `audio_models.py`, `clap.py`, `embed_audio.py`, `rank.py` (audio-text models, clip embeddings, scoring); `caption_audio.py`, `caption_index.py` (clip captions, text matching against them) |
| `learning/` | mechanism 3 and the combiner: `adapter.py` (per-model adapter), `features.py` (all scores by name), `ltr.py` (logistic regression, trained out-of-fold) |
| `analysis/` | `ablations.py` (removes one group of scores at a time and tests the difference), `breakdown.py` (per-query-type scores) |
| `data.py` | data loaders |

Shared: `src/run.py` (entry point), `src/eval.py` (metrics), `src/significance.py` (paired tests), `src/llm.py` (LLM loading), `src/device.py` (GPU checks). `src/task2/` has video loading and Whisper transcription so far.

## Results (Task 1, train nDCG@10 unless noted)
| step | train | Kaggle public |
|---|---|---|
| random | 0.003 | |
| one audio model (CLAP), original post | 0.173 | |
| + LLM rewrite (mechanism 1) | 0.214 | |
| + combining several scores | 0.256 | 0.255 |
| + adapter (mechanism 3) | 0.267 | |
| + more experts: PE-AV, CLAP music/speech, Audio Flamingo 3 captions (mechanism 2) | 0.326 | 0.317 |
| + an adapter per audio model | 0.349 | |
| **final method** (`configs/audio_final.yaml`: uniform scores, no reference audio) | **0.346** | |

What each mechanism contributes (`bash scripts/audio_final.sh ablations`, paired tests vs the full method):

| removed | nDCG@10 | change | p |
|---|---|---|---|
| nothing (final method) | 0.346 | | |
| 1. LLM rewrite (experts read only the post) | 0.301 | −0.045 | 0.0001 |
| 2. all experts but CLAP | 0.226 | −0.120 | 0.0001 |
| 2. PE-AV | 0.311 | −0.035 | 0.0001 |
| 2. caption matching | 0.325 | −0.021 | 0.007 |
| 2. CLAP | 0.337 | −0.010 | 0.09 |
| 2. CLAP music/speech | 0.340 | −0.006 | 0.35 |
| 3. adapters | 0.322 | −0.024 | 0.003 |

Experiments that did not help (whole-post input, rewriting clips into user language, fine-tuning CLAP, feedback, LLM re-ranking, other models and prompts) are described in the report; their code is kept at git tags `v1-exploration` and `v2-exploration`.

## External models and data
| name | licence | use |
|---|---|---|
| [LAION-CLAP](https://huggingface.co/lukewys/laion_clap) `630k-audioset-fusion-best.pt`, `music_speech_audioset_epoch_15_esc_89.98.pt` | CC0 1.0 | audio and text embeddings |
| [PE-AV large](https://huggingface.co/facebook/pe-av-large) (Meta Perception Encoder Audio-Visual) | Apache 2.0 | audio and text embeddings |
| [Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) | Apache 2.0 | clip captions |
| [Audio Flamingo 3](https://huggingface.co/nvidia/audio-flamingo-3-hf) | NVIDIA OneWay Noncommercial | clip captions |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache 2.0 | query rewrites |
| [bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | text embeddings |
| [faster-whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT | video transcripts |
| [RWS-Bench](https://huggingface.co/datasets/jingjin412/rws-bench-corpus) | per-clip CC (`data/audio/ATTRIBUTION.csv`); labels CC BY-NC 4.0 | Task 1 data |
