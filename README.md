# IR final project: text→audio and text→video retrieval

## Setup
```bash
uv sync                                   # install dependencies
python data/audio/download_corpus.py      # audio corpus, 3.1 GB -> data/audio/audio/
```
Video data goes in `data/video/` (`videos/`, `queries/`, `video_ids.txt`).

## Running on the GPU workstation
`data/` is not in git, so copy it over once (audio metadata is <1 MB; the audio itself is downloaded by the script):
```bash
git clone <repo-url> ir-final && cd ir-final
rsync -a <laptop>:~/ir/final/data/audio/ data/audio/ --exclude audio/   # queries, qrels, download script
rsync -a <laptop>:~/ir/final/data/video/ data/video/ --exclude '*.zip'  # ~7 GB of videos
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
