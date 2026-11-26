# IR final project: text→audio and text→video retrieval

How to reproduce the results. Method and results: [Task 1](docs/task1.md),
[Task 2](docs/task2.md), [external models and data](docs/external_resources.md).

## Tested environment
| | |
|---|---|
| OS | Ubuntu 24.04.5 LTS (kernel 6.8), x86-64 |
| GPU | NVIDIA RTX A4500, 20 GB (driver 580.178, CUDA 13.0); PyTorch 2.15.0 built for CUDA 13.2 |
| CPU / RAM | AMD Ryzen 9 7950X, 124 GB |
| Python | 3.11.18 (`.python-version` pins 3.11; uv installs it if missing) |
| Package manager | [uv](https://docs.astral.sh/uv/) 0.13.9 |

A GPU with ~20 GB of memory (RTX 20xx or newer) is needed for step 3 and for the Task 2
re-ranking in step 5; Task 1's step 4 also runs on CPU. Plan for ~140 GB of free disk space for
models (~100 GB), data (~10 GB) and caches.

## Requirements
Dependencies are listed in `pyproject.toml`, and `uv.lock` pins the exact versions that produced
the results. Main packages: `torch`, `laion-clap`, `transformers` (via `sentence-transformers`),
`accelerate`, `faster-whisper`, `librosa`, `scikit-learn`, `kagglehub`.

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
- Task 1: clip embeddings for three audio-text models, captions from two captioners, and LLM
  rewrites of all queries;
- Task 2: video transcripts, frame embeddings, and a caption of every video (~4.5 h alone).

Takes about a day in total; every step resumes where it stopped.

### 4. Task 1: final ranking
```bash
bash scripts/audio_final.sh              # final method
bash scripts/audio_final.sh ablations    # plus what each mechanism contributes
```
The Kaggle file is `runs/<time>_audio_final/submission.csv`; the training score is printed
and saved next to it. Expected: nDCG@10 ≈ 0.346 on the training queries.

### 5. Task 2: final ranking (GPU)
```bash
bash scripts/video_final.sh              # final method
bash scripts/video_final.sh ablations    # plus what each part contributes
```
The first run re-ranks the top 20 of every query with a vision-language model (~70 min,
cached). The Kaggle file is `runs/<time>_video_final/submission.csv`. Expected: MRR@10 ≈ 0.766
on train and ≈ 0.847 on dev.

## Other commands
```bash
uv run python -m src.run configs/<name>.yaml                 # one experiment (--set key=value overrides)
uv run python -m src.significance runs/<a> runs/<b>          # paired test: is b better than a?
uv run python -m src.task1.analysis.breakdown runs/<run>     # Task 1: scores by query type
uv run python -m src.task2.analysis.recall configs/<name>.yaml   # Task 2: recall@k after stage 1
uv run pytest                                                # unit tests
```

## Code layout
```
configs/            one YAML per experiment; audio_final.yaml and video_final.yaml are the final methods
scripts/            setup.sh (slow cached steps), audio_final.sh, video_final.sh
src/run.py          runs a config, scores it, logs it under runs/
src/significance.py paired tests between runs
src/common/         paths, device, metrics, cached bge-m3 text embeddings
src/task1/          query/ (LLM rewrite), experts/ (audio models, captions), learning/ (adapter, combiner), analysis/
src/task2/          experts/ (transcript, frames, captions), ranking/ (fusion, re-ranker), analysis/
```
