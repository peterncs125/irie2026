# Research Exploration reproduction guide

See [research results](research_exploration.md) and [ensemble ablations](ensemble_ablation.md). This code extends the team repository. Use the repository root for module commands.

## Run tests

From the project root, run `python -m pytest -q tests` in the project environment. The team's existing integration tests read Task 1 metadata under `data/audio/` including `corpus.csv`, `train/queries.jsonl`, `train/qrels.csv` and `test/queries.jsonl`. Keep the standalone archive's copy of the tests outside the checkout. The table commands below extract only numeric inputs and the reference table.

## Rebuild all numeric table rows

The two optional archives below contain derived outputs and are distributed separately from the code. Keep them outside Git. For Tables 3 through 10, point the script at the extracted `IRIE-7B-reproduction.zip`. Its `runs/` includes the GPT session metrics, open-model training scores and omission tests. Only the Python standard library is needed for this step.

```bash
mkdir -p runs/paper-check
unzip -q ../IRIE-7B-reproduction.zip 'runs/*' expected.tex -d runs/paper-check
python3 scripts/report_rows.py --root runs/paper-check/runs --out runs/paper-check/generated.tex
diff -u runs/paper-check/expected.tex runs/paper-check/generated.tex
```

The GPT results use recorded sessions. The open-model generation commands below cannot regenerate those sessions. The offline archives support verification from saved scores. Training from scratch additionally requires the official data, caches or encoders, and access to the listed model weights.

## Offline replay for the paper

Use the separately distributed `IRIE-replay-20261222-reviewed.zip` for the fixed-retriever experiments. The archive contains score matrices from the four open-weight rewriters, the replay program and expected CSVs. The full model and audio caches are unnecessary for this route. Each matrix has one row per query and one column per clip. It stores best-window similarities averaged across the corresponding descriptions before fusion with the post. No test rankings or raw forum posts are bundled.

Use the official Task 1 competition data obtained under the competition rules. Set AUDIO to the extracted directory containing `train/queries.jsonl`, `train/qrels.csv` and `corpus.csv`. The matrices use the original file order and the program checks both ID axes. Use the same files to reproduce the training judgments.

From the extracted replay archive run the following commands. The tested CPU environment used Ubuntu 22.04, Python 3.12 and NumPy 2.2.6. The four CSVs with per-query ranking metrics, three analysis tables and group table were identical in a separate directory with site packages disabled and only NumPy available.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.2.6
AUDIO=/path/to/data/audio
sha256sum -c SHA256SUMS
python replay_rewrite.py --audio "$AUDIO" --inputs inputs --out reproduced
diff -qr expected reproduced
# Optional paper figure
python -m pip install matplotlib
python plot_rewrites.py reproduced .
```

In the research repository the equivalent command is `python scripts/replay_rewrite.py`. Place the extracted inputs in `runs/rewrite_study/followup/inputs`. The matrices are ignored by Git. The script recomputes top-10 rankings, linear-gain nDCG, paired differences, bootstrap intervals and paired randomization tests with 10,000 draws and seed 20261219. Numerical ties can depend on the NumPy build. Compare to four decimal places across machines.

- `sensitivity.csv` contains the main table at alpha 0.5. The model codes 7b, lab, dense and glimmer refer to Qwen2.5-7B, Qwen4-35B-A3B, Qwen3.8-27B and Muse Glimmer 1.5 30B. lab_extract is strict selection, lab_C explicit paraphrase and lab_D acoustic expansion. lab_mask has only 38 rows with valid scores. Empty cells indicate untested combinations.
- `paired.csv` contains the contrasts and unadjusted p values. Holm corrections are grouped by variant across nonzero weights and retrievers, so expansion vs paraphrase has 16 tests and each regenerated single-caption model has four. The first-caption condition takes the first existing line. The single condition uses fresh generations. See `inputs/caption_audit.csv` for format checks.
- `groups.csv` includes counts of shared failures, original versus standard Qwen4 within each group and overall. `complementarity.csv` counts recoveries to at least the original score among queries hurt by the source model. Correlations are Pearson correlations. These are retrospective comparisons, not a deployable routing rule.
- For the repair figures, select rows of `clap_per_query.csv` with lab below original, then count lab_repair above lab and at least original. Automatic issue labels are separate from human ratings. See `inputs/repair_labels.csv` for training IDs and automatic labels. Illustrative cases use the corresponding training IDs. No independent human review was performed.

## Recomputing similarities and generating new text

This slower route uses the project code. See the repository README for data acquisition. Local GPU generation used an RTX 3090, Python 3.12, PyTorch 2.8.0+cu128, torchaudio 2.8.0, NumPy 2.2.6, pandas 2.3.3, librosa 0.11.0, scikit-learn 1.7.2 and PyYAML. Use Transformers 4.57.1 and laion-clap 1.1.5 for 7B and CLAP. Use a separate environment with Transformers 5.24.0, timm 1.0.32 and sentence-transformers 6.3.0 for PE-AV, Qwen2-Audio and BGE-M3. Generation also uses accelerate. The team's root lockfile describes another environment. A full clean download and retraining of every dependency was not tested.

Use one endpoint at a time on a machine with two 24 GiB RTX 3090s. The lab served Q8_0 GGUF files on llama.cpp b13019, all layers on GPU with equal layer split. The new prompt uses 12 parallel slots, total context 32768, flash attention, Jinja, temperature zero. Set reasoning off for Qwen, low effort and reasoning budget zero for Glimmer. The server alias must match MODELS in `mechanisms.py`. The client reads the path of a private text key from IRIE_KEY_FILE. Keep prompts and raw generations in separate study directories for each independent rerun. The generators resume existing files. Exact generated strings are hardware and backend dependent.

Run from the repository root with an empty study directory and the official MP3 corpus available. Switch environments and load the matching endpoint before each indicated group.

```bash
# 7B and CLAP environment
python -m src.task1.analysis.rewrite_study prepare
python -m src.task1.analysis.rewrite_study generate --models 7b
python -m src.task1.analysis.single_caption 7b
python -m src.task1.experts.embed_audio --tag clap_fusion_w10
python -m src.task1.experts.embed_audio --tag clap_msa_w10

# Qwen4 endpoint
export IRIE_KEY_FILE=/path/to/private-key-file
BASE=http://127.0.0.1:18080/v1
python -m src.task1.analysis.rewrite_study generate --models lab --base "$BASE"
python -m src.task1.analysis.knowledge
python -m src.task1.analysis.mechanisms lab controls mask repair --base "$BASE"
python -m src.task1.analysis.single_caption lab --workers 12 --base "$BASE"

# Qwen3.8 endpoint
python -m src.task1.analysis.mechanisms dense full --base "$BASE" --workers 12
python -m src.task1.analysis.single_caption dense --base "$BASE" --workers 12

# Glimmer endpoint
python -m src.task1.analysis.mechanisms glimmer full --base "$BASE" --workers 12
python -m src.task1.analysis.single_caption glimmer --base "$BASE" --workers 12

# CLAP environment
python -m src.task1.analysis.followup clap --single
python -m src.task1.analysis.followup msa --single

# PE-AV and caption environment
python -m src.task1.experts.embed_audio --tag peav_large_w30
python -m src.task1.analysis.batch_captions --batch 10
python -m src.task1.analysis.followup peav --single
python -m src.task1.analysis.followup caption --single
python scripts/replay_rewrite.py
```

The followup exporter reads open-weight study files independently of GPT outputs. The broader controlled_eval and rewrite_summary scripts also cover separate historical GPT comparisons. Use a fresh cache when changing corpus order or encoders. Previously generated model output can differ from a fresh run, including greedy decoding in different batch sizes.
