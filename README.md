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
uv run python -m src.run configs/audio_clap_ref.yaml --set reference.alpha=0.7 --set name=try_a07
bash scripts/sweep_reference.sh           # grid over reference alpha and k
uv run pytest                             # unit tests
```
`--set key=value` overrides any config value (dotted keys for nested ones) without editing the YAML; the override ends up in the run's saved config.
Each run writes `runs/<timestamp>_<name>/` (config, scores, per-query scores, `submission.csv`) and appends a row to `runs/summary.csv`.

Scoring: Task 1 (nDCG@10) on the 279 train queries; Task 2 (MRR@10) on train (106) and dev (60). Test labels are never used.

## Task 1 methods
- **CLAP zero-shot** (`method: clap`): LAION-CLAP embeds the query text and every 10 s window of every clip; a clip's score is its best window (`window_agg: max`).
- **Query text** (`text_mode`): `title`, `title_query` (cut at 77 tokens), `chunks` (one piece per sentence), `rewrite` (1-3 short captions written by an LLM from the post, `src/task1/rewrite.py`), `rewrite+title_query`.
- **Reference audio** (`reference:`): clips judged relevant for the k most similar *train* queries act as example audio; `score = alpha * text + (1 - alpha) * reference` after z-scoring both. A train query never uses its own labels, and test queries use only train labels.
- **Clip captions** (`src/task1/caption_audio.py`): Qwen2-Audio-7B-Instruct writes a caption for each clip (up to three 30 s segments for long clips). bge-m3 then matches the *whole* post against the captions as text (`src/task1/caption_index.py`), avoiding CLAP's 77-token limit.
- **Learned fusion** (`method: fusion`, `src/task1/ltr.py`): a logistic regression weighs several scores per (query, clip) pair (`features`, listed in `src/task1/features.py`). It is trained on the judged pairs in `qrels.csv` (rejected clips are hard negatives) plus random unjudged clips. Train scores are out-of-fold (5-fold over queries).
- **LLM re-ranking** (`rerank:`, `src/task1/rerank.py`): Qwen2.5-7B-Instruct reads the post and the captions of each top-20 clip and answers Yes/No; its Yes-vs-No margin is mixed with the fusion score.

- **Doc2query** (`src/task1/doc2query.py`): the reverse of query rewriting. An LLM reads each clip's captions and writes 5 forum-style requests the clip would answer; a real post is matched against them with bge-m3 (features `d2q_max`, `d2q_mean`). Uses no labels.

Run the whole caption/fusion/re-rank chain with `bash scripts/audio_fusion.sh` (after the CLAP embeddings exist).

### Research comparison: which direction to translate
Users describe sounds by context and impression; models describe them acoustically. `bash scripts/audio_directions.sh` compares, with the same bge-m3 matcher: no translation (post vs captions), user→item (LLM rewrite vs captions), item→user (post vs pseudo-requests), and both.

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
| LAION-CLAP `630k-audioset-fusion-best.pt` | https://huggingface.co/lukewys/laion_clap | CC0 1.0 | audio and query text embeddings |
| Qwen2.5-7B-Instruct | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache 2.0 | rewrites audio queries into captions; re-ranks top candidates |
| Qwen2-Audio-7B-Instruct | https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct | Apache 2.0 | captions every audio clip |
| bge-m3 | https://huggingface.co/BAAI/bge-m3 | MIT | text embeddings of posts and clip captions |
| faster-whisper (Whisper large-v3) | https://huggingface.co/Systran/faster-whisper-large-v3 | MIT | video speech transcripts |
| RWS-Bench | https://huggingface.co/datasets/jingjin412/rws-bench-corpus | per-clip CC (see `data/audio/ATTRIBUTION.csv`), labels CC BY-NC 4.0 | Task 1 corpus and queries |
