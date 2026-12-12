# R 階段進度（課程專題，機器 A）

> 由 `course_ml/scripts/r_progress.py` 依 `course_ml/outputs/r/` 的狀態產生（2026-12-12 20:45），不要手動改。
> 佇列：`course_ml/scripts/r_queue.sh`（tmux session `r_queue`）。狀態是「訓練中／評估中」但佇列沒有在跑，代表上次被中斷；重跑佇列會從那裡接著做。
> 時間是 `date +%s` 量的牆上時間（h:mm）。

- 資料：本機資料集 `local/metaworld_r10_clip`（`course_ml/outputs/r/dataset`；10 個任務 × 50 集，動作裁到 [-1, 1]；R0 建立與驗證）。N=10、25 用 `--dataset.episodes` 選集，清單在 `course_ml/data/splits.csv`。
- R1 指令確認（SmolVLA N=50 seed 1000，200 步）：loss@100 0.755 → @200 0.553；max_memory_reserved 3.45 GiB。
- R2（ACT N=50 seed 1000，2,000 步）：steps/s 11.765；max_memory_reserved 3.81 GiB；nvidia-smi 峰值 5267 MiB（基準 881）；loss@100 10.39 → @2000 0.967。
- ACT 步數（R2）：20,000 ÷ 4.82（SmolVLA steps/s，R1）= 4149 s；4149 s × 11.765（ACT steps/s，R2）= 48817 步；取整到千位 49000；上限 100,000 → **49000 步**
- ACT 設定：LeRobot 0.7.0 預設（ResNet18 骨幹載入 ImageNet 預訓練權重並跟著訓練，chunk_size 100、n_action_steps 100、學習率 1e-5），輸入只用影像與 4 維狀態。骨幹用 ImageNet 權重是 Claude 的建議，使用者 2026-12-12 同意。
- 各任務結果：`course_ml/results/runs.csv`；每個設定的完整指令與數字：`course_ml/results/R_configs.csv`。

| # | 設定 | 狀態 | 成功率（成功集數／集數） | 訓練 | 評估 | 合計 | 備註 |
|---|---|---|---|---|---|---|---|
| 1 | `smolvla_n50_s1000` | 完成 | 51.0 %（102／200） | 1:09 | 0:17 | 1:26 |  |
| 2 | `act_n50_s1000` | 完成 | 57.5 %（115／200） | 1:09 | 0:14 | 1:23 |  |
| 3 | `smolvla_n10_s1000` | 完成 | 48.0 %（96／200） | 1:09 | 0:17 | 1:27 |  |
| 4 | `smolvla_n25_s1000` | 完成 | 54.5 %（109／200） | 1:09 | 0:17 | 1:26 | 2026-12-12 03:29 Windows Update 自動重新開機，第一次訓練在第 4,246 步中斷（還沒存 checkpoint，沒有舊輸出可保留），15:43 佇列重啟後從頭重訓；2026-12-12 15:51 使用者手動重新開機套用 Windows 更新，第二次訓練在第 2,062 步中斷，16:27 佇列重啟後從頭重訓 |
| 5 | `act_n10_s1000` | 完成 | 51.5 %（103／200） | 1:11 | 0:14 | 1:26 |  |
| 6 | `act_n25_s1000` | 完成 | 59.5 %（119／200） | 1:10 | 0:13 | 1:23 |  |
| 7 | `smolvla_n50_s1001` | 等待 |  |  |  |  |  |
| 8 | `act_n50_s1001` | 等待 |  |  |  |  |  |
| 9 | `smolvla_n10_s1001` | 等待 |  |  |  |  |  |
| 10 | `smolvla_n25_s1001` | 等待 |  |  |  |  |  |
| 11 | `act_n10_s1001` | 等待 |  |  |  |  |  |
| 12 | `act_n25_s1001` | 等待 |  |  |  |  |  |
| 13 | `smolvla_n50_s1002` | 等待 |  |  |  |  |  |
| 14 | `act_n50_s1002` | 等待 |  |  |  |  |  |
| 15 | `smolvla_n10_s1002` | 等待 |  |  |  |  |  |
| 16 | `smolvla_n25_s1002` | 等待 |  |  |  |  |  |
| 17 | `act_n10_s1002` | 等待 |  |  |  |  |  |
| 18 | `act_n25_s1002` | 等待 |  |  |  |  |  |
