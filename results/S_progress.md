# S 階段進度（課程專題，機器 A，訓練佇列 S2–S4）

> 由 `course_ml/train_vla/s_progress.py` 依 `course_ml/outputs/s/` 的狀態產生（2026-12-15 10:01），不要手動改。
> 佇列：`course_ml/train_vla/s_queue.sh`（tmux session `s_queue`；S4 由 `s4_queue.sh` 接著跑）。狀態是「訓練中／評估中」但佇列沒有在跑，代表上次被中斷；重跑佇列會從那裡接著做。
> 時間是 `date +%s` 量的牆上時間（h:mm）。

- 資料、10 個任務、splits、評估方式和 R 階段相同（每任務 20 集、`--seed=1000`、`--eval.batch_size=5`）。
- 另一個 Claude Code 視窗同時在跑評估（S0、S1），所以 steps/s 與時間只記錄，不和 R 階段比較；nvidia-smi 峰值可能含那個視窗的用量（max_memory_reserved 只算這個程序）。別的程式佔用 GPU 的停止門檻是 5 GB。
- S2（smolvla_noexpert）：`--policy.type=smolvla --policy.load_vlm_weights=true`，另加 `--policy.pad_language_to=max_length --policy.prefix_length=0 --policy.num_expert_layers=0` 讓設定和 smolvla_base_mw 相同（比對：`course_ml/train_vla/s2_compare.py`）。相機 key 用資料集原本的 `observation.image`（fresh 初始化不接受 rename_map）。
- S3：SmolVLA 60,000 步時學習率排程不縮放（warmup 1,000 步、cosine 到第 30,000 步降到 2.5e-6，之後維持），第 20,000 步的學習率約 2.7e-5，R 階段 20,000 步的設定在這一步已降到 2.5e-6，所以第一個 checkpoint 和 R 不是同一條件。ACT 沒有學習率排程（固定 1e-5），第 49,000 步和 R 的學習率條件相同。
- S4 量測（X-VLA N=50 seed 1000，2,000 步）：steps/s 4.455；max_memory_reserved 10.34 GiB；nvidia-smi 峰值 11904 MiB（基準 828）；loss@100 0.727 → @2000 0.101。
- X-VLA 步數：20,000 ÷ 4.82（SmolVLA steps/s，R1）= 4149 s；4149 s × 4.455（X-VLA steps/s，S4 量測）= 18485 步；取整到千位 18000；上限 100,000 → **18000 步**
- S4 評估：X-VLA 照官方設定用 bfloat16，lerobot-eval 無法把 bfloat16 動作轉成 numpy（12/14 15:29 評估檢查兩次 TypeError 後停止）；使用者決定改用 `course_ml/train_vla/xvla_eval_fp32.py`：照原樣跑 lerobot-eval，只把 select_action 輸出的動作轉成 float32，模型仍用 bfloat16 計算。
- 各任務結果：`course_ml/results/runs.csv`（model 欄：smolvla_noexpert、smolvla_long、act_long、xvla；S3 的 note 欄寫 steps=<步數>）；每一行的完整指令與數字：`course_ml/results/S_configs.csv`。

| # | 階段 | 設定 | 評估的 checkpoint | 狀態 | 成功率（成功集數／集數） | 訓練 | 評估 | 備註 |
|---|---|---|---|---|---|---|---|---|
| 1 | S2 | `smolvla_noexpert_n50_s1000` | 最後（last） | 完成 | 46.5 %（93／200） | 1:23 | 0:24 |  |
| 2 | S2 | `smolvla_noexpert_n10_s1000` | 最後（last） | 完成 | 48.0 %（96／200） | 1:14 | 0:17 |  |
| 3 | S2 | `smolvla_noexpert_n50_s1001` | 最後（last） | 完成 | 49.0 %（98／200） | 1:23 | 0:23 |  |
| 4 | S2 | `smolvla_noexpert_n10_s1001` | 最後（last） | 完成 | 48.0 %（96／200） | 1:11 | 0:17 |  |
| 5 | S2 | `smolvla_noexpert_n50_s1002` | 最後（last） | 完成 | 48.5 %（97／200） | 1:10 | 0:17 |  |
| 6 | S2 | `smolvla_noexpert_n10_s1002` | 最後（last） | 完成 | 50.0 %（100／200） | 1:11 | 0:17 |  |
| 7 | S3 | `smolvla_long_n50_s1000` | 20000 步 | 完成 | 53.0 %（106／200） | 3:31 | 0:16 |  |
| 8 | S3 | `smolvla_long_n50_s1000` | 40000 步 | 完成 | 56.5 %（113／200） | 3:31 | 0:16 |  |
| 9 | S3 | `smolvla_long_n50_s1000` | 60000 步 | 完成 | 56.0 %（112／200） | 3:31 | 0:16 |  |
| 10 | S3 | `act_long_n50_s1000` | 49000 步 | 完成 | 57.5 %（115／200） | 3:31 | 0:14 |  |
| 11 | S3 | `act_long_n50_s1000` | 98000 步 | 完成 | 58.5 %（117／200） | 3:31 | 0:14 |  |
| 12 | S3 | `act_long_n50_s1000` | 147000 步 | 完成 | 60.5 %（121／200） | 3:31 | 0:13 |  |
| 13 | S4 | `xvla_n50_s1000` | 最後（last） | 完成 | 50.0 %（100／200） | 1:25 | 0:26 |  |
| 14 | S4 | `xvla_n10_s1000` | 最後（last） | 完成 | 53.0 %（106／200） | 1:27 | 0:26 |  |
| 15 | S4 | `xvla_n25_s1000` | 最後（last） | 完成 | 47.0 %（94／200） | 1:11 | 0:18 |  |
| 16 | S4 | `xvla_n50_s1001` | 最後（last） | 完成 | 50.5 %（101／200） | 1:08 | 0:17 |  |
| 17 | S4 | `xvla_n10_s1001` | 最後（last） | 完成 | 54.0 %（108／200） | 1:08 | 0:17 |  |
| 18 | S4 | `xvla_n25_s1001` | 最後（last） | 完成 | 58.0 %（116／200） | 1:08 | 0:16 |  |
| 19 | S4 | `xvla_n50_s1002` | 最後（last） | 完成 | 47.0 %（94／200） | 1:08 | 0:17 |  |
| 20 | S4 | `xvla_n10_s1002` | 最後（last） | 完成 | 55.5 %（111／200） | 1:08 | 0:16 |  |
| 21 | S4 | `xvla_n25_s1002` | 最後（last） | 完成 | 49.5 %（99／200） | 1:08 | 0:18 |  |
