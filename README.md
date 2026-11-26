# IR final project: text→audio and text→video retrieval

How to reproduce the results. Method and results are described in [docs/](docs/):
[Task 1 method](docs/task1_method.md), [Task 1 results](docs/task1_results.md),
[Task 2 method](docs/task2_method.md), [Task 2 results](docs/task2_results.md),
[external models and data](docs/external_resources.md).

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
cached). The Kaggle file is `runs/<time>_video_final/submission.csv`. Expected: MRR@10 ≈ 0.765
on train and ≈ 0.835 on dev.

## Other commands
```bash
uv run python -m src.run configs/<name>.yaml           # one experiment (--set key=value overrides)
uv run python -m src.significance runs/<a> runs/<b>    # paired test: is b better than a?
uv run python -m src.task1.analysis.breakdown runs/<run>   # Task 1: scores by query type
uv run python -m src.task2.recall configs/<name>.yaml      # Task 2: how deep the answer is (recall@k)
uv run pytest                                          # unit tests
```
