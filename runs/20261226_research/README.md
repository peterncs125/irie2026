# Research Exploration 結果與核對方式

這份快照保存報告用的數值、分組、四模型的候選排名和推論計時。目錄與會被重跑覆蓋的原始輸出分開。日期是整理日期。未收錄論壇原文、原始生成紀錄、權重、音訊或大型中間矩陣。

## 核對表格

在專案根目錄使用 Python 標準函式庫即可執行。

```bash
python3 scripts/report_rows.py --root runs/20261226_research --out generated.tex
python3 runs/20261226_research/timing/summary.py
```

- [四模型候選排名](open_comparison/7b_lab_dense_glimmer/average.csv) 有 200 題，每題含十個依序排列且不重複的 corpus ID。這是用四個開放權重模型生成的測試排名，不含 GPT。使用原有向量快取重訓後，200 題的前十名與順序全部一致。這份檔案沒有隱藏榜分數。
- [五折成績](open_comparison/7b_lab_dense_glimmer/results.csv) 與 [逐題分數](open_comparison/7b_lab_dense_glimmer/per_query.csv) 對應 279 題訓練集。每個模型先獨立訓練排序器，再對每個候選音檔平均四個決策分數後取前十名。平均欄是重新排序後的 nDCG@10。四模型平均 .3635，重跑 7B 為 .3406。合併特徵另有重訓差異，見[重現指南](../../docs/rewrite_reproduction.md)。
- [移除模型](open_comparison/ablation/omissions.csv) 與 [每題勝負](open_comparison/ablation/per_query.csv) 可協助分析。hit_count.csv 保留名次與分數，省略 caption 文字。
- [固定檢索器](rewrite_study/followup/results) 與 [分組和比較](rewrite_study/mechanisms) 涵蓋研究表格所需數值。lab 是 Qwen4，dense 是 Qwen3.8，glimmer 是 Muse Glimmer。Glimmer 用 [Meta 原模型](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) 的 [ggml-org Q8_0](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/tree/4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa)。SHA256 為 `96a42f913739867535d7d8ee2037ac74f7d2d8d858f08da9afb511af79459af5`。
- GPT 比較由 VS Code 的 Codex 子代理執行，工作階段記錄的型號為 `gpt-6-luna`、`gpt-6.1-terra`、`gpt-6.2-sol`、`gpt-6.3-astra`。這些名稱只描述本次工作階段。分組由 Codex 的 `gpt-6.3-astra` 依標題與內文指定，關鍵字與連結旗標協助篩查，沒有獨立人工複核。[knowledge.py](../../src/task1/analysis/knowledge.py) 以查詢 ID 固定具名、依賴外部範例、情境三組，其餘歸直接描述。規則沒有使用 qrels 或分數。分組屬探索性分析，未實施事前盲評。

## 重跑成本測量

[原始計時](timing.csv) 對應 test_001 到 test_010，第一題另暖機一次。每次送一個請求，測量完整回應時間，每次結束後以 nvidia-smi 取樣該程序各 GPU 的 MiB，用最大合計除以 1024。這是觀測值，可能漏掉瞬間峰值。模型載入和切換、離線建索引及跨階段傳檔皆排除。各階段使用同樣的十題，總成本是各平均值的和。兩台機器均為 24 GiB RTX 3090。

以下需完整研究快取、官方資料及[指南](../../docs/rewrite_reproduction.md)的對應模型環境。以 repo 根目錄為工作目錄。準備私有暫存目錄，勿上傳原始 prompts。

```bash
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
t=runs/20261226_research/timing
d=$(mktemp -d)
python "$t/bench.py" prepare > "$d/prompts.json"
python "$t/bench.py" "$d/prompts.json" 7b > "$d/7b.jsonl"
```

雙卡主機使用 llama.cpp b13019，設定 LLAMA_SERVER 和 LAB_GGUF、DENSE_GGUF、GLIMMER_GGUF 為實際檔案路徑。使用同一份 prompts.json 與 bench.py。腳本只在沒有其他 GPU 計算程序時啟動本機暫存服務。單一模型依序載入，12 個槽位共用 32768 context。一次一題。

```bash
python "$t/bench.py" "$d/prompts.json" dense lab glimmer > "$d/large.jsonl"
```

檢索使用保存的四組改寫及音檔特徵。fit 階段會核對封存的 200 題排名，需相符才能存下排序器權重。CLAP 環境執行 fit 和 clap，切換到 PE-AV 和 BGE-M3 環境後使用同一暫存目錄執行 pe。只計後兩階段的 TIMING 行，各自略過首筆暖機。使用固定權重，略去不影響同一查詢排序的模型截距。

```bash
python "$t/retrieval.py" fit "$d"
python "$t/retrieval.py" clap "$d"
python "$t/retrieval.py" pe "$d"
```

這是線上計算成本的分段估計。檢索階段重新編碼既有改寫，與改寫計時分開，未計原始文字生成結果在不同批次可能產生的差異。
