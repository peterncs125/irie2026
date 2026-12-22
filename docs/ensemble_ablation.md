# 7B 勝負與模型移除實驗

## 重建表格

以下重建表格與重新排序指令在獨立的 `IRIE-7B-reproduction.zip` 解壓後的根目錄執行。若從團隊 repo 操作，請先參閱[重現指南](rewrite_reproduction.md)。只需要 Python 3.10 以上版本的標準函式庫。

```bash
python3 scripts/report_rows.py --out generated.tex
diff -u expected.tex generated.tex
```

## 從五折驗證的原始分數重新排序

準備官方資料 data/audio/corpus.csv、data/audio/train/queries.jsonl、data/audio/train/qrels.csv。套件中不包含這些競賽資料。以 Python 3.12、NumPy 2.2.6、pandas 2.3.3 測試。

```bash
python -m scripts.ensemble_ablation --out reproduced
for f in omissions.csv vs_7b.csv per_query.csv
do
    diff -u runs/open_comparison/ablation/$f reproduced/$f
done
```

runs/open_comparison/ablation/oof.npz 保存四個獨立模型對 279 題、2,239 個音檔的五折驗證決策分數。每次去掉一個模型，先平均其餘三個模型對每個音檔的分數，再重排取前十名。以個別模型、四模型平均、三個 Qwen 的逐題分數核對上輪紀錄。omissions.csv 的 gain、勝平負均以加回該模型為正方向。每次使用同樣的 10,000 次配對 bootstrap 和雙尾符號隨機化檢定，seed 0，四項比較一起做 Holm 校正。平均增益以未四捨五入的分數計算。

vs_7b.csv 是各模型相對 7B 的條件勝負幅度。per_query.csv 中 beat_all 與 lost_all 以 7B 的角度記錄，mixed 表示至少一個模型贏 7B 且另一個輸 7B。這三種情形以外還有部分或全部平手的題目。

## 敲擊次數實驗

hit_count.csv 含兩個檢索器、四個模型、四種文字版本的排名與分數。7B 替換原位置的片語，其餘模型在句尾加入片語。每題已固定原文半數權重，原文仍有次數資訊。用同一模型的 two 和 three 對照可隔離數字更動。absent 與 three 的差異還含其他詞及標點。此例由觀察過失敗的題目挑選，只作診斷。

若需要重新編碼或重新訓練，以下指令須在完整專案根目錄執行，先依 docs/rewrite_reproduction.md 準備改寫、模型與特徵快取。離線壓縮檔只包含重新排序與產表所需資料及本次新增程式。

```bash
python -m src.task1.analysis.contest export-oof
python -m scripts.ensemble_ablation
python -m src.task1.analysis.hit_count
```
