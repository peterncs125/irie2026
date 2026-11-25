# IR final project: text→audio and text→video retrieval

How to reproduce the results. Method and results are described in [docs/](docs/):
[Task 1 method](docs/task1_method.md), [Task 1 results](docs/task1_results.md),
[external models and data](docs/external_resources.md).

## Tested environment
| | |
|---|---|
| OS | Ubuntu 24.04.5 LTS (kernel 6.8), x86-64 |
| GPU | NVIDIA RTX A4500, 20 GB (driver 580.178, CUDA 13.0); PyTorch 2.15.0 built for CUDA 13.2 |
| CPU / RAM | AMD Ryzen 9 7950X, 124 GB |
| Python | 3.11.18 (`.python-version` pins 3.11; uv installs it if missing) |
| Package manager | [uv](https://docs.astral.sh/uv/) 0.13.9 |

A GPU with ~20 GB of memory (RTX 20xx or newer) is needed for step 3; everything after it also
runs on CPU. Plan for ~110 GB of free disk space for models (~85 GB), data and caches.

## Requirements
Dependencies are listed in `pyproject.toml`, and `uv.lock` pins the exact versions that produced
the results. Main packages: `torch`, `laion-clap`, `transformers` (via `sentence-transformers`),
`accelerate`, `bitsandbytes`, `faster-whisper`, `librosa`, `scikit-learn`, `kagglehub`.

## Steps

### 1. Install
```bash
uv sync
```

### 2. Get the data
Accept each competition's rules on kaggle.com and create an API token (Settings → API), then:
```bash
uv run python -c "
import kagglehub; kagglehub.login()
kagglehub.competition_download('irie2026-rwsbench', output_dir='data/audio')
kagglehub.competition_download('irie-2026-short-video-retrieval-challenge', output_dir='data/video')"
```
Unzip any zip inside its folder.

### 3. Run the slow steps once (GPU)
```bash
bash scripts/setup.sh
```
Downloads the audio corpus (3.1 GB) and the models, then computes and caches in `cache/`:
clip embeddings for three audio-text models, captions from two captioners, LLM rewrites of
all queries, and video transcripts. Takes several hours; every step resumes where it stopped.

### 4. Task 1: final ranking
```bash
bash scripts/audio_final.sh              # final method
bash scripts/audio_final.sh ablations    # plus what each mechanism contributes
```
The Kaggle file is `runs/<time>_audio_final/submission.csv`; the training score is printed
and saved next to it. Expected: nDCG@10 ≈ 0.346 on the training queries.

## Other commands
```bash
uv run python -m src.run configs/<name>.yaml           # one experiment (--set key=value overrides)
uv run python -m src.significance runs/<a> runs/<b>    # paired test: is b better than a?
uv run python -m src.task1.analysis.breakdown runs/<run>   # scores by query type
uv run pytest                                          # unit tests
```
