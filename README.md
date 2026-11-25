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
3. On a GPU machine (≥16 GB, RTX 20xx or newer): `bash scripts/workstation.sh`.
   It downloads the audio and runs every slow step once; results are cached in `cache/`.

## Run experiments
```bash
bash scripts/audio_fusion.sh                     # Task 1 baselines + learned fusion
bash scripts/audio_directions.sh                 # Task 1 research comparison
bash scripts/audio_ablation.sh                   # Task 1: which scores / rewrite prompts matter
bash scripts/audio_long_text.sh                  # Task 1: does CLAP's 77-token text limit hurt?
bash scripts/audio_models.sh                     # Task 1: LAION-CLAP vs Meta PE-AV
bash scripts/audio_feedback_prior.sh             # Task 1: pseudo-relevance feedback, clip prior
bash scripts/audio_adapter.sh                    # Task 1: learned query adapter
bash scripts/audio_rerank.sh                     # Task 1: audio-LLM listens to the top 20 and re-ranks
bash scripts/audio_finetune.sh                   # Task 1: fine-tune CLAP's text side on train labels
bash scripts/audio_pretrain.sh                   # Task 1: pre-train on LLM pseudo-requests first
bash scripts/audio_better_captions.sh            # Task 1: compare stronger captioners on a small gate set
bash scripts/audio_diversity.sh                  # Task 1: more audio models and captioners in the fusion
bash scripts/audio_simplify.sh                   # Task 1: smaller fusion; what each score contributes
bash scripts/audio_experts.sh                    # Task 1: "use" captions and a second text matcher
bash scripts/audio_big_rewrite.sh                # Task 1: query rewrites with a 32B LLM in 4-bit
uv run python -m src.task1.breakdown runs/<run>  # score on clear requests vs film refs / links
uv run python -m src.significance runs/<a> runs/<b>   # is b really better than a? (paired test)
bash scripts/audio_significance.sh               # significance of the main Task 1 findings
uv run python -m src.run configs/<name>.yaml     # one experiment
uv run python -m src.run configs/<name>.yaml --set ltr.C=0.1 --set name=try   # override a value
uv run pytest                                    # unit tests
```
Each run saves its config, scores and Kaggle `submission.csv` in `runs/<time>_<name>/`, and adds a row to `runs/summary.csv`.

## How Task 1 works
```
clips ──► CLAP embeddings (10 s windows) ─────────────┐
clips ──► Qwen2-Audio captions ──► LLM pseudo-requests ┼─► features.py ─► ltr.py ─► ranking
posts ──► LLM rewrites ───────────────────────────────┘   (one score     (learned
                                                            per signal)    weights)
```

| file (`src/task1/`) | role |
|---|---|
| `pipeline.py` | methods: `random`, `clap` (text vs audio), `fusion` (learned combination) |
| `audio_models.py` | audio-text models behind one interface (LAION-CLAP, PE-AV), chosen by `audio_tag` |
| `embed_audio.py`, `clap.py`, `rank.py`, `text.py` | audio/query embeddings and scoring |
| `caption_audio.py`, `caption_index.py` | clip captions; bge-m3 text matching against them |
| `rewrite.py` | post → short sound captions (user → item language) |
| `doc2query.py` | clip captions → forum-style requests (item → user language) |
| `reference.py` | clips relevant to similar train queries |
| `adapter.py` | learned map from query text vector towards the audio judges accepted |
| `audio_rerank.py` | Qwen2-Audio hears each top clip and judges it against the post |
| `finetune.py` | fine-tunes CLAP's text side on the train labels (audio side frozen) |
| `features.py`, `ltr.py` | all scores; logistic regression with 5-fold out-of-fold training |

Shared: `src/run.py` (entry point), `src/eval.py` (metrics), `src/significance.py` (paired tests), `src/llm.py` (LLM helper). `src/task2/` has video loading and Whisper transcription so far.

## Results (Task 1, train nDCG@10)
| method | config | score |
|---|---|---|
| random | `audio_random` | 0.003 |
| CLAP, title only | `audio_clap_title` | 0.095 |
| CLAP, title + body | `audio_clap_title_query` | 0.173 |
| CLAP, + LLM rewrite | `audio_clap_rewrite_tq` | 0.193 |
| bge-m3, post vs captions | `audio_caption_post` | 0.113 |
| learned fusion | `audio_fusion` | 0.245 |
| fusion + LLM re-rank | tag `v1-exploration` | 0.256 (Kaggle 0.255) |
| fusion + adapter | `audio_fusion` + adapter | 0.267 |
| fusion + adapter + PE-AV scores | see `audio_better_captions.sh` | 0.301 (Kaggle 0.278) |

Main finding so far: people describe sounds by context ("the sound in every horror trailer"), models by acoustics. The research comparison tests whether to translate the query into item language or the items into user language.

Older exploration code (re-ranking, sentence chunking, etc.) lives at git tag `v1-exploration`.

## External models and data
| name | licence | use |
|---|---|---|
| [LAION-CLAP](https://huggingface.co/lukewys/laion_clap) `630k-audioset-fusion-best.pt` | CC0 1.0 | audio and text embeddings |
| [PE-AV](https://huggingface.co/facebook/pe-av-base) (Meta Perception Encoder Audio-Visual) | Apache 2.0 | audio and text embeddings (alternative to CLAP) |
| [Qwen3-Omni-30B-A3B-Captioner](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Captioner) | Apache 2.0 | candidate clip captioner (4-bit) |
| [Audio Flamingo 3](https://huggingface.co/nvidia/audio-flamingo-3-hf) | NVIDIA OneWay Noncommercial | candidate clip captioner |
| [Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) | Apache 2.0 | clip captions |
| [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct) / [14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | Apache 2.0 | query rewrites with a bigger LLM (4-bit) |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache 2.0 | query rewrites, pseudo-requests |
| [bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | text embeddings |
| [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | Apache 2.0 | second text embedder for caption matching |
| [faster-whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT | video transcripts |
| [RWS-Bench](https://huggingface.co/datasets/jingjin412/rws-bench-corpus) | per-clip CC (`data/audio/ATTRIBUTION.csv`); labels CC BY-NC 4.0 | Task 1 data |
