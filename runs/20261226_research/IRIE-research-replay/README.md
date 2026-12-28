# IRIE Research Exploration

從團隊 repo 的 research-exploration 分支根目錄執行。假設解壓縮後的 IRIE-research-replay 目錄與 repo 並列。

只核對表格可使用 Python 3.12 標準函式庫。

```bash
python scripts/verify_research.py ../IRIE-research-replay
```

若有官方 Task 1 的 corpus.csv、train/queries.jsonl 和 train/qrels.csv，可用 Python 3.12、NumPy 2.2.6 和 pandas 2.3.3 重排音檔。

```bash
python scripts/verify_research.py ../IRIE-research-replay --audio data/audio
```

詳見分支內 docs/rewrite_reproduction.md。這是以封存數值與相似度重算的資料包。報告的 Joint features 保留原始數值。audit/joint-diff.csv 列出從快取重訓時有差異的八題。