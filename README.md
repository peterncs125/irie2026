# IR final project: text→audio (Task 1), text→video (Task 2), Research Exploration

Team 1. This branch (`final-submission`) holds the code for all three parts of the final project and
the steps to reproduce every submitted result. Everything runs from the command line; no step asks for
manual input, manual query rewriting, or manual selection of results.

| part | what was submitted | command | where it was run | time |
|---|---|---|---|---|
| Task 1, base system | 14 scores, one ranker (7B rewriter). Train nDCG@10 0.346, public 0.345 | `bash scripts/audio_final.sh` | RTX A4500 20 GB; re-run on Colab A100 | index 2.7 h once, then minutes |
| Task 1, final submissions | four rankers averaged + LoRA fine-tuned PE-AV text scores (train 0.376, public 0.387); the same + cross-encoder re-ranking of the top 20 (train 0.379, public 0.390) | `uv run python -m final.four_rewriters` then `bash final/run_final.sh` | Colab A100 (40 GB / 80 GB) | about 1 h + 10 min |
| Task 2 | MRR@10 0.766 train, 0.847 dev | `bash scripts/video_final.sh` | RTX A4500 20 GB | captions 4.5 h once, re-ranking 70 min |
| Research Exploration | tables and figures of the report section | `python3 scripts/report_rows.py --root runs/20261226_research --out generated.tex` | CPU (from archived per-query scores); generation on 2× RTX 3090 | seconds; full regeneration: see `docs/rewrite_reproduction.md` |

Method and results: [Task 1](docs/task1.md), [Task 1 final submissions](final/README.md),
[Task 2](docs/task2.md), [Research Exploration](docs/research_exploration.md) (in Chinese),
[external models and data](docs/external_resources.md),
[full experiment log](docs/experiment_log.md) (in Chinese).

## Tested environments

| | workstation (Task 1 base, Task 2) | Google Colab (Task 1 final submissions) | lab server (Research Exploration) |
|---|---|---|---|
| OS | Ubuntu 24.04.5 LTS (kernel 6.8), x86-64 | Ubuntu 24.04.5 LTS | not recorded |
| GPU | NVIDIA RTX A4500, 20 GB (driver 580.178, CUDA 13.0) | NVIDIA A100-SXM4, 40 GB (12/26) and 80 GB (12/27), driver 580.82.07 | 2× NVIDIA RTX 3090, 24 GB each |
| CPU / RAM | AMD Ryzen 9 7950X, 124 GB | 12 vCPU Xeon 2.20 GHz, 167 GB | not recorded |
| Python | 3.11.18 | 3.11.18 (virtual environment made by uv) | 3.12 |
| PyTorch | 2.15.0 (CUDA 13.2 build) | 2.15.0+cu132, transformers 5.24.0, scikit-learn 1.9.1, numpy 2.4.6 | 2.8.0+cu128 (see `docs/rewrite_reproduction.md`) |
| Package manager | [uv](https://docs.astral.sh/uv/) 0.13.9 | uv 0.14.0 | pip |
| Other | | llama.cpp tag `b13019` (commit 7f6ead1), ffmpeg 6.1.1 | llama.cpp tag `b13019` |

GPU memory needed: 20 GB for the base systems of Task 1 and Task 2; 37 GB for the largest of the three
extra rewriters of the Task 1 final submissions (a 24 GB card is enough for the fine-tuning and re-ranking
steps, which peak at 17 GB). Plan for about 140 GB of free disk space for models (about 100 GB), data
(about 10 GB) and caches; the three extra rewriters are downloaded one at a time (up to 49 GB) and deleted
after use.

## Requirements

Dependencies are listed in `pyproject.toml`, and `uv.lock` pins the exact versions. Main packages:
`torch`, `laion-clap`, `transformers` (via `sentence-transformers`), `accelerate`, `faster-whisper`,
`librosa`, `scikit-learn`, `kagglehub`. The Task 1 final steps need nothing beyond these, plus a
llama.cpp server binary for the three larger rewriters (`final/build_llama.sh` builds it; needs git,
cmake, a C++ compiler and the CUDA toolkit).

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
  rewrites of all queries (2.7 h on an A100 for the 2,239 clips);
- Task 2: video transcripts, frame embeddings, and a caption of every video (about 4.5 h alone).

Takes about a day in total on the workstation; every step resumes where it stopped.

### 4. Task 1: base system
```bash
bash scripts/audio_final.sh              # base system
bash scripts/audio_final.sh ablations    # plus what each mechanism contributes
```
The Kaggle file is `runs/<time>_audio_final/submission.csv`; the training score is printed
and saved next to it. Expected: nDCG@10 ≈ 0.346 on the training queries (0.3485 on the Colab re-run).

### 5. Task 1: the two final submissions (GPU)
```bash
bash final/build_llama.sh                 # once: llama.cpp server, 10 to 20 min
uv run python -m final.four_rewriters     # three larger rewriters, four rankers averaged, about 1 h
bash final/run_final.sh                   # LoRA fine-tuning + cross-encoder re-ranking, about 10 min
```
`final/run_final.sh` writes `submissions/task1_final_finetuned.csv` (public 0.387) and
`submissions/task1_final_finetuned_reranked.csv` (public 0.390), prints the training scores
(expected 0.3761 and 0.3787, 5-fold out-of-fold), and compares both files query by query with the
files we submitted (`submissions/submitted/`). Details, settings and costs: [final/README.md](final/README.md).

The same steps as Colab notebooks: `final/colab/task1_four_rewriters_colab.ipynb` (the notebook that
produced the cached index and the four-ranker average on 12/26) and
`final/colab/verify_task1_final_colab.ipynb` (re-runs `final/run_final.sh` from the cached index and
compares with the submitted files; about 20 minutes).

### 6. Task 2: final ranking (GPU)
```bash
bash scripts/video_final.sh              # final method
bash scripts/video_final.sh ablations    # plus what each part contributes
```
The first run re-ranks the top 20 of every query with a vision-language model (about 70 min,
cached). The Kaggle file is `runs/<time>_video_final/submission.csv`. Expected: MRR@10 ≈ 0.766
on train and ≈ 0.847 on dev.

### 7. Research Exploration
```bash
python3 scripts/report_rows.py --root runs/20261226_research --out generated.tex   # the tables, from archived per-query scores
python3 runs/20261226_research/timing/summary.py                                   # per-post cost of each rewriter
```
Both need only the Python standard library. Regenerating the rewrites and similarities with the
open-weight models, and retraining the rankers, is described step by step in
[docs/rewrite_reproduction.md](docs/rewrite_reproduction.md) and
[docs/ensemble_ablation.md](docs/ensemble_ablation.md).

## What was re-run, and what was not

We state this plainly so that the numbers can be read correctly.

- **Task 1 base system**: built by one member on the workstation and re-run from scratch by another
  member on Colab (train 0.3485 vs 0.346; public 0.34552 vs 0.345). Small differences between machines
  are expected (GPU model, batch sizes of the language models).
- **Task 1 final submissions**: the cached index and the rewrites of the four models were computed once
  (12/26). The fine-tuning and the re-ranking were then re-run from that cache; the re-run gave the
  submitted rankings again for all 200 test queries (same ten clips, same order). A complete re-run
  from raw audio would repeat the 2.7 h index and the 1 h of rewriting; language-model outputs can
  differ slightly between runs and machines, so a from-scratch run is expected to reproduce the scores
  closely but not necessarily every ranking.
- `final/four_rewriters.py` and `final/build_llama.sh` are the command-line form of cells 5 to 10 of the
  Colab notebook. The notebook is what was actually run; the two files were checked for syntax and
  against the notebook, not executed end to end on a GPU.
- `final/build_scores.py`, `final/lora_ft.py`, `final/ce_rerank.py` and `final/verify.py` are the code
  that produced the submissions (run on Colab as scripts). After being moved into `final/` they were
  run again end to end on a small synthetic copy of the data (CPU, stand-in models) to check that the
  packaged commands work.
- **Task 2** and the **generation steps of Research Exploration** were run by one member on the
  workstation and the lab server; they were not re-run on a second machine.
- Models and rules: Tasks 1 and 2 use only open-weight models that run locally; nothing is sent to an
  API. Training labels are used only through 5-fold cross-validation; test queries are only ranked.
  The Research Exploration section additionally reports a comparison with GPT sessions
  (`runs/20261226_research/README.md`); those outputs are not used in any Task 1 or Task 2 submission.

## Other commands
```bash
uv run python -m src.run configs/<name>.yaml                 # one experiment (--set key=value overrides)
uv run python -m src.significance runs/<a> runs/<b>          # paired test: is b better than a?
uv run python -m src.task1.analysis.breakdown runs/<run>     # Task 1: scores by query type
uv run python -m src.task2.analysis.recall configs/<name>.yaml   # Task 2: recall@k after stage 1
uv run python -m final.verify <a.csv> <b.csv>                # are two Task 1 submission files the same?
uv run pytest                                                # unit tests (need the competition data)
```

## Code layout
```
configs/            one YAML per experiment; audio_final.yaml and video_final.yaml are the base methods
scripts/            setup.sh (slow cached steps), audio_final.sh, video_final.sh, research scripts
src/run.py          runs a config, scores it, logs it under runs/
src/significance.py paired tests between runs
src/common/         paths, device, metrics, cached bge-m3 text embeddings
src/task1/          query/ (LLM rewrite), experts/ (audio models, captions), learning/ (adapter, combiner), analysis/ (research)
src/task2/          experts/ (transcript, frames, captions), ranking/ (fusion, re-ranker), analysis/
final/              Task 1 final submissions: four_rewriters.py, build_scores.py, lora_ft.py, ce_rerank.py, run_final.sh, verify.py
final/colab/        the Colab notebooks
final/experiments/  scripts of the experiments that did not enter the final system (kept as a record)
submissions/submitted/   the two Task 1 files selected on Kaggle
docs/               methods, results, research write-up, experiment log
runs/               archived runs behind the report's numbers
```
