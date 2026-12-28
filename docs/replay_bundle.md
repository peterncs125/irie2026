# 驗證包（IRIE-research-replay）是什麼、怎麼做出來

[重現指南](rewrite_reproduction.md) ｜ [五折驗證與模型移除](ensemble_ablation.md)

## 它是什麼

驗證包是 Research Exploration 那次完整執行的**存檔**，不是原始資料，也不是執行程式的必要條件。
從零開始做（重現指南第 3、4 節）的時候它還不存在；跑完之後，把產物收集起來，就是這一包。

模型生成的文字很難逐字重現，所以把那一次執行的過程產物記錄下來；也因為要能重現報告的數字，才需要把它附上。它有兩個用途：

- **省時間**：最花時間的兩步（用模型算相似度、訓練四個排序器）已經算好存起來，之後不需要 GPU 和模型也能重新排名、重算表格。
- **對得上報告**：重新生成的模型輸出每次會略有不同，要得到和報告完全相同的數字，只能用當初那次的存檔。

裡面只有訓練題與音檔的編號和數值分數，沒有貼文原文、沒有音檔、沒有測試題，也沒有模型寫出來的改寫文字。
原本 `hit_count.csv` 有一欄 `caption` 存了某一篇訓練貼文的改寫文字；放上 GitHub 的版本已經把這一欄拿掉（等同下面的 `--drop-captions`），檢查碼也跟著更新。

## 放在哪裡

GitHub 的 `final-submission` 分支：[`runs/20261226_research/IRIE-research-replay/`](https://github.com/peterncs125/irie2026/tree/final-submission/runs/20261226_research/IRIE-research-replay)。
它和同一個資料夾裡的逐題分數存檔放在一起，因為兩者是同一次執行的產物：逐題分數比較小，矩陣比較大（181 MB）。

## 每個檔案從哪裡來

驗證包裡的 `runs/` 和工作目錄的 `runs/` 是同樣的相對路徑；`inputs/` 對應 `runs/rewrite_study/followup/inputs/`。

| 驗證包裡的檔案 | 內容 | 由誰產生 | 重現指南 |
|---|---|---|---|
| `inputs/{clap,msa,peav,caption}.npz` | 279 題的每種文字版本，對 2,239 個音檔的相似度（每個檢索器 18 種版本） | `python -m src.task1.analysis.followup <檢索器> --single` | 第 3 節 |
| `inputs/caption_audit.csv` | 單句描述的格式統計 | 同上（加 `--single` 時寫出） | 第 3 節 |
| `runs/rewrite_study/followup/results/` 的 8 個 csv | 逐題 nDCG、成對比較、互補性、分組 | `python scripts/replay_rewrite.py` | 第 3 節 |
| `runs/rewrite_study/mechanisms/groups.json` | 題目分組與 112 題共同題組 | `python -m src.task1.analysis.knowledge` | 第 3 節 |
| `runs/rewrite_study/mechanisms/*_per_query.csv` | 含 GPT 欄位的逐題分數 | `python -m src.task1.analysis.controlled_eval <檢索器>` | 沒有列在指令清單 |
| `runs/rewrite_study/mechanisms/{comparisons,subgroups,recovery}.csv` | 上面逐題分數的彙整 | `python -m src.task1.analysis.rewrite_summary` | 沒有列在指令清單 |
| `runs/open_comparison/7b_lab_dense_glimmer/{per_query,results}.csv` | 四個完整系統與平均的五折分數 | `python -m src.task1.analysis.contest … --train-only --models 7b lab dense glimmer` | 第 4 節 |
| `runs/open_comparison/ablation/oof.npz` | 四個排序器對 279 題 × 2,239 個音檔的五折決策分數 | `python -m src.task1.analysis.contest export-oof` | 第 4 節 |
| `runs/open_comparison/ablation/{per_query,vs_7b,omissions}.csv` | 移除一個模型的比較 | `python -m scripts.ensemble_ablation` | 第 4 節 |
| `runs/open_comparison/ablation/hit_count.csv` | 「三次敲擊」案例的名次與分數 | `python -m src.task1.analysis.hit_count` | 第 4 節補充說明 |
| `expected.tex` | 報告表格數字的對照檔 | `scripts/report_rows.py`（打包程式會自動產生） | 第 1 節 |
| `SHA256SUMS` | 每個檔案的檢查碼 | 打包程式自動產生 | |
| `README.md` | 使用說明 | 打包程式自動產生 | |

以下三項**沒有可以從零重跑的指令**，只能沿用當初的存檔：

- `mechanisms/*_per_query.csv` 裡的 GPT 欄位（luna、terra、sol、astra）：來自當時的對話紀錄，無法重新生成。
- `inputs/repair_labels.csv`（Qwen4 對自己改寫的自動標籤）：repo 裡找不到寫出這個檔案的程式，來源請向做這部分的組員確認。
- `audit/joint-diff.csv`（重訓後有差異的 8 題）：一次性的比對結果，見重現指南第 5 節。

## 怎麼打包

先確認上表的檔案都已經在 `runs/` 底下（照重現指南第 3、4 節跑完，或手上有當初的 `runs/`）。然後在 repo 根目錄執行：

```bash
python3 scripts/make_replay_bundle.py                      # 讀 runs/，在 repo 旁邊建立 IRIE-research-replay/ 和 .zip
python3 scripts/make_replay_bundle.py --audit path/to/joint-diff.csv   # 一併放進 audit/joint-diff.csv
python3 scripts/make_replay_bundle.py --drop-captions      # 要公開的版本：拿掉 hit_count.csv 的文字欄
```

這支程式只**收集** `runs/` 裡已經算好的檔案，不會去生成它們；要生成得先跑重現指南第 3、4 節。它做四件事：把上表的檔案照原本的相對路徑複製過去、用 `scripts/report_rows.py` 產生 `expected.tex`、寫出 `README.md`、
最後替每個檔案算檢查碼寫成 `SHA256SUMS`。只用 Python 標準函式庫。缺檔時會列出缺哪些並停止，不會產生不完整的包。

## 怎麼確認打包正確

```bash
python3 scripts/verify_research.py ../IRIE-research-replay                    # 只核對表格
python3 scripts/verify_research.py ../IRIE-research-replay --audio data/audio # 連排名一起重算（需要官方訓練資料、NumPy、pandas）
```

2026-12-29 用組員原本那一包做過對照：把它的檔案放回 `runs/` 的位置，再用這支程式重新打包，
得到的資料檔與 `expected.tex` 和原本那一包逐位元相同（`README.md` 的文字和 `SHA256SUMS` 的排列順序不同）。
