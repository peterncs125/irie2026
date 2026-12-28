# Task 1 效率紀錄

- 顯示卡：NVIDIA A100-SXM4-40GB（40 GB）
- 環境：cuda 2.15.0+cu132 13.2
- 日期：2026-12-26

有「接續」標記的步驟中途斷過線，時間不完整，報告不要引用。

## 每一步

| 步驟 | 分鐘 | 數量 | 每個（秒） | 顯示卡最高（GB） | 接續 | 備註 |
|---|---|---|---|---|---|---|
| rewrite_7b | 2.2 | 479 題（一次 8 題） | 0.28 | 16.5 | 是 |  |
| rewrite_study_prepare | 0.1 |   |  | 0.5 |  |  |
| gguf_download_dense | 1.4 |   |  |  |  | bartowski/Qwen3.8-27B-GGUF ['Qwen3.8-27B-Q8_0.gguf'] 29.1 GB |
| server_load_dense | 0.3 |   |  | 30.4 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja |
| rewrite_dense_train | 2.9 | 279 題（同時 12 題） | 0.63 | 30.4 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja |
| rewrite_dense_test | 4.2 | 200 題（一次 1 題） | 1.25 | 30.4 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja |
| gguf_download_glimmer | 1.4 |   |  |  |  | ggml-org/Muse-Glimmer-1.5-30B-GGUF ['Muse-Glimmer-1.5-30B-Q8_0.gguf'] 29.6 GB |
| server_load_glimmer | 0.3 |   |  | 29.0 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja --reasoning-budget 0 |
| rewrite_glimmer_train | 6.7 | 279 題（同時 12 題） | 1.43 | 29.0 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja |
| rewrite_glimmer_test | 26.9 | 200 題（一次 1 題） | 8.07 | 29.0 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja |
| gguf_download_lab | 2.3 |   |  |  |  | ggml-org/Qwen4-35B-A3B-GGUF ['Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf', 'Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf', 'Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf'] 49.0 GB |
| server_load_lab | 0.8 |   |  | 37.1 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja |
| rewrite_lab_train | 5.8 | 279 題（一次 1 題） | 1.25 | 37.2 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja |
| rewrite_lab_test | 3.5 | 200 題（一次 1 題） | 1.05 | 37.2 |  | -ngl 999 -c 32768 -np 12 -fa on --jinja |
| embed_clap_fusion_w10 | 10.6 | 2239 個音檔 | 0.28 | 2.0 |  |  |
| embed_clap_msa_w10 | 10.8 | 2239 個音檔 | 0.29 | 2.1 |  |  |
| embed_peav_large_w30 | 18.8 | 2239 個音檔 | 0.51 | 12.1 |  |  |
| caption_qwen2_audio | 63.3 | 2239 個音檔 | 1.70 | 18.0 |  |  |
| caption_audio_flamingo3 | 56.7 | 2239 個音檔 | 1.52 | 16.6 |  |  |
| audio_final_7b_run | 3.8 | 479 題（排序） | 0.48 | 8.1 |  |  |
| contest_text_clap_fusion_w10_7b_lab_dense_glimmer | 0.3 |   |  | 1.7 |  |  |
| contest_text_clap_msa_w10_7b_lab_dense_glimmer | 0.4 |   |  | 1.8 |  |  |
| contest_text_peav_large_w30_7b_lab_dense_glimmer | 0.3 |   |  | 5.8 |  |  |
| contest_evaluate_7b_lab_dense_glimmer | 3.7 | 479 題（4 個排序器加合併） | 0.46 | 3.3 |  |  |
| timing_task1 | 6.4 |   |  | 18.1 |  |  |

## 改寫模型的取捨（準確度對成本）

| 改寫模型 | 訓練題 nDCG@10（這次重跑） | 改寫每題（秒，一次 1 題） | 顯示卡最高（GB） | 模型檔（GB） |
|---|---|---|---|---|
| Qwen2.5-7B | 0.3502 | 見 timing_task1.csv 的 rewrite 那一列 | 16.5 |  |
| Qwen4-35B-A3B | 0.3577 | 1.05 | 37.2 | 49.0 |
| Qwen3.8-27B | 0.3517 | 1.25 | 30.4 | 29.1 |
| Muse Glimmer 1.5 30B | 0.3594 | 8.07 | 29.0 | 29.6 |

- 四個排序器平均：訓練題 nDCG@10 = 0.3656；只用 7B = 0.3502。
- 三個大模型的改寫時間合計每題 10.4 秒（一個接一個跑），另外還要加 7B 的時間。
- 三個大模型一次只能載入一個，要輪流載入；載入時間見上表的 server_load 各列。
- 完整的檢定結果（和 7B 的差、95% 區間、p 值）在 four_models/results.csv。

## 報告裡要跟著更新的地方

- Task 1 的效率段落（離線時間、每題時間）：同學的數字是 A4500 量的；這次是 A100，換機器的數字要註明機器，不要混在同一句。
- Research Exploration 裡「Further Analysis」前面的紅字 TODO（三個模型每題幾秒、顯示卡記憶體、四個排序器平均的總成本）：用上面這張表回答。
- Research Exploration 的 RQ4：如果第二份有交到 Kaggle，把「沒有量榜上成績」那句改成實際的公開榜分數。
- 模型表（Table 的 Q8_0 那幾列）和參考文獻：GGUF 來源以 run_info.json 記錄的為準。
- external_resources.md（research 分支）：補上三個大的改寫模型和授權。