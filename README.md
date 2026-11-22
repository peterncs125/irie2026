# IR final project: text→audio and text→video retrieval

## Setup
```bash
uv sync                                   # install dependencies
python data/audio/download_corpus.py      # audio corpus, 3.1 GB -> data/audio/audio/
```
Video data goes in `data/video/` (`videos/`, `queries/`, `video_ids.txt`).

## Running on the GPU workstation
```bash
git clone <repo-url> ir-final && cd ir-final
uv sync
```

### Data from Kaggle
`data/` is not in git; both tasks are downloaded from Kaggle.

| task | competition | goes to |
|---|---|---|
| audio | `irie2026-rwsbench` | `data/audio/` |
| video | `irie-2026-short-video-retrieval-challenge` | `data/video/` |

1. On kaggle.com, open each competition page and accept its rules (downloads fail until you do).
2. Create an API token: kaggle.com → Settings → API → *Create New Token*. Keep it secret.
3. Log in and download both in one command. `login()` prompts for the token and keeps it in memory only, so it must run in the same process as the downloads:
   ```bash
   uv run python -c "
   import kagglehub
   kagglehub.login()
   print(kagglehub.competition_download('irie2026-rwsbench', output_dir='data/audio'))
   print(kagglehub.competition_download('irie-2026-short-video-retrieval-challenge', output_dir='data/video'))
   "
   ```
4. If a download is a zip, unzip it inside its folder. Expected layout:
   - `data/audio/`: `README.md`, `corpus.csv`, `download_corpus.py`, `train/`, `test/`. The MP3s (3.1 GB) are hosted on Hugging Face; `scripts/workstation.sh` fetches them into `data/audio/audio/` with `download_corpus.py`.
   - `data/video/`: `queries/`, `video_ids.txt`, `videos/`. Videos may end up in `videos/videos/`; the code accepts both.

To avoid typing the token each time, put it in `~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME`/`KAGGLE_KEY` environment variables instead and drop `kagglehub.login();`.

### Run everything
```bash
bash scripts/workstation.sh        # download audio, embed, transcribe, score all audio configs
```
`WHISPER_MODEL=small bash scripts/workstation.sh` picks a smaller Whisper. To bring results back, copy `cache/` (and `runs/`) to the other machine.
The default PyTorch wheel needs an NVIDIA GPU of compute capability ≥ 7.5 (RTX 20xx or newer); `src/device.py` falls back to CPU otherwise.

## Run an experiment
```bash
uv run python -m src.run configs/audio_random.yaml
uv run pytest                             # metric tests
```
Each run writes `runs/<timestamp>_<name>/` (config, scores, per-query scores, `submission.csv`) and appends a row to `runs/summary.csv`.

Scoring: Task 1 (nDCG@10) on the 279 train queries; Task 2 (MRR@10) on train (106) and dev (60). Test labels are never used.

## Layout
```
src/eval.py        nDCG@10, MRR@10, label loaders
src/run.py         config -> rankings -> scores + logs
src/task1/         audio pipeline
src/task2/         video pipeline
configs/           one YAML per experiment
cache/             embeddings, transcripts, captions (git-ignored)
runs/              run outputs (summary.csv is tracked)
```

## Results
| run | task | train | dev |
|---|---|---|---|
| random | audio (nDCG@10) | 0.003 | – |
| random | video (MRR@10) | 0.000 | 0.017 |

## External data and models
| name | link | licence | use |
|---|---|---|---|
| RWS-Bench | https://huggingface.co/datasets/jingjin412/rws-bench-corpus | per-clip CC (see `data/audio/ATTRIBUTION.csv`), labels CC BY-NC 4.0 | Task 1 corpus and queries |
