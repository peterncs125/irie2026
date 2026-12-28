# 7B 勝負與模型移除實驗

> 註（2026-12-29）：驗證包已經解壓好，放在 GitHub 的 `final-submission` 分支：[`runs/20261226_research/IRIE-research-replay/`](https://github.com/peterncs125/irie2026/tree/final-submission/runs/20261226_research/IRIE-research-replay)。所以下面「解壓」那一步可以跳過，指令裡的 `../IRIE-research-replay` 請換成這個路徑，並在 repo 根目錄執行（用它跑過表格核對，結果是 PASS）。沒有這個資料夾時，在根目錄執行 `bash run_research.sh`，一樣能從 `runs/20261226_research/` 重建報告表格。這個驗證包是什麼、每個檔案從哪裡來、怎麼打包，見 [replay_bundle.md](replay_bundle.md)。

## 直接驗證封存結果

在研究分支的根目錄操作。依[重現指南第 1 節](rewrite_reproduction.md)解壓 `IRIE-research-replay.zip` 到 repo 上一層，準備官方 Task 1 的 corpus.csv、train/queries.jsonl 和 train/qrels.csv，安裝 NumPy 與 pandas。

```bash
python scripts/verify_research.py ../IRIE-research-replay --audio data/audio
```

若只想重算模型移除實驗並保留輸出，可執行以下指令。三次 diff 都應沒有差異。

```bash
ref=../IRIE-research-replay/runs/open_comparison/ablation
python -m scripts.ensemble_ablation --inputs "$ref" --audio data/audio --out runs/check-ensemble
for f in omissions.csv vs_7b.csv per_query.csv
do
    diff -u "$ref/$f" "runs/check-ensemble/$f"
done
```

## 如何解讀數字

runs/open_comparison/ablation/oof.npz 保存四個獨立模型對 279 題、2,239 個音檔的五折驗證決策分數。每次去掉一個模型，先平均其餘三個模型對每個音檔的分數，再重排取前十名。以個別模型、四模型平均、三個 Qwen 的逐題分數核對上輪紀錄。omissions.csv 的 gain、勝平負均以加回該模型為正方向。每次使用同樣的 10,000 次配對 bootstrap 和雙尾符號隨機化檢定，seed 0，四項比較一起做 Holm 校正。平均增益以未四捨五入的分數計算。

vs_7b.csv 是各模型相對 7B 的條件勝負幅度。per_query.csv 中 beat_all 與 lost_all 以 7B 的角度記錄，mixed 表示至少一個模型贏 7B 且另一個輸 7B。這三種情形以外還有部分或全部平手的題目。

## 敲擊次數實驗

hit_count.csv 含兩個檢索器、四個模型、四種文字版本的排名與分數。7B 替換原位置的片語，其餘模型在句尾加入片語。每題已固定原文半數權重，原文仍有次數資訊。用同一模型的 two 和 three 對照可隔離數字更動。absent 與 three 的差異還含其他詞及標點。此例由觀察過失敗的題目挑選，只作診斷。

## 從本機特徵重訓

請在獨立副本依[重現指南第 3、4 節](rewrite_reproduction.md)準備改寫、音訊向量與音檔描述。整合驗證包只有分數和統計資料。前兩行指令用訓練資料重建五折預測並分析。最後一行是在 CLAP 環境重新編碼敲擊案例。

```bash
python -m src.task1.analysis.contest export-oof
python -m scripts.ensemble_ablation
python -m src.task1.analysis.hit_count
```

新流程會在 `runs/open_comparison/ablation/` 同時建立 `oof.npz` 和 `rankers.csv`。程式優先用後者核對重新排序的結果。為支援封存的實驗，缺少此檔時才會讀取 `runs/open_comparison/7b_lab_dense_glimmer/per_query.csv`。Joint features 是另外重訓的一列，沒有參與三模型或四模型的分數平均。
