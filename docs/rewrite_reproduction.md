# Research Exploration 重現指南

> 註（2026-12-29）：驗證包已經解壓好，放在 GitHub 的 `final-submission` 分支：[`runs/20261226_research/IRIE-research-replay/`](https://github.com/peterncs125/irie2026/tree/final-submission/runs/20261226_research/IRIE-research-replay)。所以下面「解壓」那一步可以跳過，指令裡的 `../IRIE-research-replay` 請換成這個路徑，並在 repo 根目錄執行（用它跑過表格核對，結果是 PASS）。沒有這個資料夾時，在根目錄執行 `bash run_research.sh`，一樣能從 `runs/20261226_research/` 重建報告表格。第 3、4 節不需要這個資料夾。這個驗證包是什麼、每個檔案從哪裡來、怎麼打包，見 [replay_bundle.md](replay_bundle.md)。

[研究問題與結果](research_exploration.md) ｜ [五折驗證與模型移除](ensemble_ablation.md)

所有指令從團隊 repo 的 `research-exploration` 分支根目錄執行。先選擇要驗證到哪一層。

| 目標 | 必要輸入 | 驗證範圍 |
|---|---|---|
| 重建論文表格 | 研究分支、另附的 `IRIE-research-replay.zip`、Python 3.12 | 從封存逐題分數產生 Table 3–10 的數值列，含 Table 6(a) 和 (b) |
| 重算排名和統計 | 上列資料、官方 Task 1 訓練資料與音檔清單、NumPy、pandas | 用封存相似度及五折決策分數重新排名，核對 8 + 3 份 CSV |
| 重訓完整排序器 | 原始訓練改寫、音訊向量、音檔描述和模型環境 | 重算含 Joint features 的七列五折成績，完全不讀測試查詢 |
| 從頭生成描述 | 官方資料與音檔、開放權重模型、相容的推論端點 | 重新進行開放模型實驗。GPT 部分只有工作階段紀錄衍生的分數 |

## 1. 用封存資料驗證

將另附的整合包解壓到 repo 的上一層。這份 ZIP 合併舊的兩份重現包，附更新後的 LaTeX 對照檔。不要把整合包解壓至正在重訓的 runs 目錄。舊包的 expected.tex 尚未包含 Table 6(b)。

```bash
unzip -q ../IRIE-research-replay.zip -d ..
python3 scripts/verify_research.py ../IRIE-research-replay
```

上面只核對表格數值列，使用標準函式庫。案例文字、名次、正文敘述和圖片不在這個比對範圍內。若要取得產表結果，執行以下指令。

```bash
python3 scripts/report_rows.py --root ../IRIE-research-replay/runs --out generated.tex
```

若要重算排名，先依 [README](../README.md) 取得官方資料。data/audio 下需有 corpus.csv、train/queries.jsonl 和 train/qrels.csv，維持原始 ID 順序。這個流程不讀 MP3、測試查詢或模型權重。使用獨立的 CPU 環境。

```bash
python3.12 -m venv ../irie-replay-env
. ../irie-replay-env/bin/activate
python -m pip install numpy==2.2.6 pandas==2.3.3
python scripts/verify_research.py ../IRIE-research-replay --audio data/audio
```

成功時會顯示表格、SHA256SUMS、8 份檢索 CSV 及 3 份模型移除 CSV 的 PASS。程式使用暫存目錄，逐位元組比較。若環境不同造成差異，應檢查差值和排序，避免直接覆蓋原結果。圖一可用已保存的權重掃描資料另行產生。

```bash
python -m pip install matplotlib
python scripts/plot_rewrites.py ../IRIE-research-replay/runs/rewrite_study/followup/results runs/figures
```

## 2. 解讀輸出

模型代碼 7b、lab、dense、glimmer 依序代表 Qwen2.5 7B、Qwen4、Qwen3.8 27B 與 Glimmer。每個檢索器先對候選音檔計分，再對描述平均。配對檢定與 bootstrap 各使用 10,000 次抽樣，固定檢索器的 seed 為 20261219，完整系統為 0。

- `sensitivity.csv` contains the main table at alpha 0.5. The model codes 7b, lab, dense and glimmer refer to Qwen2.5-7B, Qwen4-35B-A3B, Qwen3.8-27B and Muse Glimmer 1.5 30B. lab_extract is strict selection, lab_C explicit paraphrase and lab_D acoustic expansion. lab_mask has only 38 rows with valid scores. Empty cells indicate untested combinations.
- `paired.csv` contains the contrasts and unadjusted p values. Holm corrections are grouped by variant across nonzero weights and retrievers, so expansion vs paraphrase has 16 tests and each regenerated single-caption model has four. The first-caption condition takes the first existing line. The single condition uses fresh generations. See `inputs/caption_audit.csv` for format checks.
- `groups.csv` includes counts of shared failures, original versus standard Qwen4 within each group and overall. `complementarity.csv` counts recoveries to at least the original score among queries hurt by the source model. Correlations are Pearson correlations. These are retrospective comparisons, not a deployable routing rule.
- For the repair figures, select rows of `clap_per_query.csv` with lab below original, then count lab_repair above lab and at least original. Automatic issue labels are separate from human ratings. See `inputs/repair_labels.csv` for training IDs and automatic labels. Illustrative cases use the corresponding training IDs. No independent human review was performed.

## 3. 重新生成開放模型的文字與相似度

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
python -m src.task1.analysis.mechanisms 7b mask
python -m src.task1.analysis.mechanisms lab controls mask repair --base "$BASE"
python -m src.task1.analysis.single_caption lab --workers 12 --base "$BASE"

# Qwen3.8 endpoint
python -m src.task1.analysis.mechanisms dense full controls mask --base "$BASE" --workers 12
python -m src.task1.analysis.single_caption dense --base "$BASE" --workers 12

# Glimmer endpoint
python -m src.task1.analysis.mechanisms glimmer full mask --base "$BASE" --workers 12
python -m src.task1.analysis.single_caption glimmer --base "$BASE" --workers 12

# CLAP environment
python -m src.task1.analysis.followup clap --single
python -m src.task1.analysis.followup msa --single

# PE-AV and caption environment
python -m src.task1.experts.embed_audio --tag peav_large_w30
python -m src.task1.analysis.batch_captions --model Qwen/Qwen2-Audio-7B-Instruct --batch 10
python -m src.task1.analysis.followup peav --single
python -m src.task1.analysis.followup caption --single
python scripts/replay_rewrite.py
```

The followup exporter reads open-weight study files independently of GPT outputs. The broader controlled_eval and rewrite_summary scripts also cover separate historical GPT comparisons. Use a fresh cache when changing corpus order or encoders. Previously generated model output can differ from a fresh run, including greedy decoding in different batch sizes.

## 4. 從訓練資料建立完整排序器

使用獨立副本，避免覆寫舊的研究結果。完成第 3 節後，另產生第二種音檔描述。完整系統使用 Qwen2-Audio 和 Audio Flamingo 3 兩者。若已具備這兩種描述與三種音訊向量，可以沿用，請先確認語料順序、切窗、編碼器版本都相同。

```bash
# PE-AV and caption environment
python -m src.task1.analysis.batch_captions --model nvidia/audio-flamingo-3-hf --batch 1
python -m src.task1.analysis.contest peav_large_w30 --train-only --models 7b lab dense glimmer

# CLAP environment
python -m src.task1.analysis.contest clap_fusion_w10 --train-only --models 7b lab dense glimmer
python -m src.task1.analysis.contest clap_msa_w10 --train-only --models 7b lab dense glimmer

# Environment with sentence-transformers and BGE-M3 available
python -m src.task1.analysis.contest export-oof
python -m scripts.ensemble_ablation
```

三個向量預先計算步驟只為了批次編碼和分開使用兩種環境。有齊相容的文字向量快取時可以略過。完整系統會額外使用原文的 BGE-M3 向量，以及兩組音檔描述的向量。若本機沒有對應快取，需要能載入 BAAI/bge-m3。

- 訓練改寫來自 `runs/rewrite_study/` 下的 `7b.json`、`lab.json`、`mechanisms/dense_full.json` 和 `mechanisms/glimmer_full.json`。缺少原始研究檔時可以讀完整的既有改寫快取。若研究文字與原有快取不同，程式使用依內容建立的新標籤，保留舊的訓練與測試合併快取。
- `export-oof` 會產出 `runs/open_comparison/ablation/oof.npz` 及 `rankers.csv`。後者包含四個單獨模型、合併特徵、三個 Qwen 平均與四模型平均。下游會在同一資料夾讀取 rankers.csv，舊包則回讀原本的四模型逐題比較檔。重算排名、重訓排序器為不同步驟。
- 若要重跑三次敲擊的案例，在 CLAP 環境執行 `python -m src.task1.analysis.hit_count`。此檢查要求原有 7B 片語及基準分數。若新生成的文字不同，請另行分析，不應直接當作原案例。
- 若另外需要產生測試排名，請先依 scripts/setup.sh 的 Task 1 步驟建立 7B 訓練與測試改寫。分別切換到對應模型端點後，對 lab、dense、glimmer 各執行一次 `python -m src.task1.analysis.mechanisms MODEL test --base "$BASE"`（以模型代碼取代 MODEL）。再分環境重跑上方三個音訊編碼指令並去掉 `--train-only`，最後執行 `python -m src.task1.analysis.contest evaluate --models 7b lab dense glimmer`。這條流程會讀測試查詢並產生排名檔，驗證論文不需要它。

## 5. 已知差異與測試

封存 Table 9 的 Joint features 是 0.35573305（94 勝、91 平、94 負）。以本機快取重訓後得到 0.35579565（94 勝、92 平、93 負），8 題分數不同，詳見整合包的 audit/joint-diff.csv。固定重建特徵、改變排序器訓練與預測階段的 BLAS 執行緒數仍得到相同的重訓分數，差異來源尚未定位。其餘六列逐題相同。論文沿用封存結果並附註重訓差異。

團隊的完整測試請在專案環境執行 `python -m pytest -q tests`。部分既有整合測試還會讀取 data/audio/test/queries.jsonl。這是團隊測試的額外需求，固定分數重算和只用訓練查詢的排序器流程都不需這個檔案。
