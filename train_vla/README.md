# train_vla：② 從零訓練的 ACT 與 ③ SmolVLA 微調（成員 A）

作者：成員 A（GitHub：Omamibebeom），使用 Claude Code 協助撰寫。

## 怎麼執行

- 所有指令都在 A 本機的 `vla-bringup` 根目錄執行，所以路徑開頭是 `course_ml/`（對應這個 repo 的根目錄）。各程式的用法寫在檔案開頭的註解。
- 訓練環境：先 `source course_ml/env_mw.sh`，載入 conda 環境 `lerobot-mw`（LeRobot 0.7.0、metaworld 3.0.0、mujoco 3.3.0）。完整套件清單在 `env/`。
- `r_queue.sh` 用 `python scripts/train_with_mem.py` 訓練。這個檔在 A 的實驗室 repo，不在這裡。它只是呼叫 `lerobot-train` 的 `main()`，結束時多印出 GPU 峰值記憶體；要重跑時，換成 `lerobot-train`、參數不變即可。

## 檔案

K 階段：確認模擬器、資料集、訓練、評估都能動（結果見 `results/2026-12-06_k_smoke.md`）

| 檔案 | 用途 |
|---|---|
| `probe_sim.py` | K2：用 LeRobot 0.7.0 的方式建立 Meta-World 環境，reset 後走隨機動作 |
| `list_hub_files.py` | K3：不下載資料，只查 Hub 上資料集的檔案清單與大小 |
| `probe_metaworld.py` | K3：探測 `lerobot/metaworld_mt50`，不做完整下載 |
| `download_metaworld.py` | K4：完整下載資料集，確認集數與幀數 |
| `make_smolvla_base_mw.py` | 複製 `lerobot/smolvla_base`，把輸入改成 Meta-World 的 4 維 state 與一台相機 |
| `run_k5_smolvla.sh` | K5：SmolVLA 訓練煙霧測試 |
| `make_sample_obs_mw.py` | 存一筆 Meta-World 觀測（第 0 集第 0 幀），給下一行的前向計算測試用 |
| `check_checkpoint_mw.py` | K5：確認存出的 checkpoint 能重新載入並完成一次前向計算 |
| `run_k6_eval.sh` | K6：用 K5 的 checkpoint 跑 `lerobot-eval`，測同時跑多個環境 |

T 階段：給組員 B 的狀態檔

| 檔案 | 用途 |
|---|---|
| `export_state.py` | T0：匯出每一幀的 39 維狀態、4 維動作與索引（`data/metaworld_mt50_state.npz`、`data/episodes.csv`） |

R 階段：正式實驗（結果見 `results/R_all_seeds.md`）

| 檔案 | 用途 |
|---|---|
| `make_splits.py` | R0：示範數清單 `data/splits.csv`，每個任務取 episode_index 最小的前 N 集 |
| `make_r_dataset.py` | R0：只含 10 個任務、動作裁到 [-1, 1] 的本機資料集（500 集） |
| `check_r_dataset.py` | R0：本機資料集和原資料集對照驗證 |
| `r_episodes.py` | 把 `splits.csv` 換成 `lerobot-train` 的 `--dataset.episodes` |
| `r_act_steps.py` | R2：算 ACT 的正式步數，讓訓練時間約等於 SmolVLA 的 20,000 步 |
| `r_queue.sh` | R 階段佇列：依序訓練＋評估 18 個設定，一次只跑一個 GPU 工作 |
| `r_train_summary.py` | 從 `train.log` 算 loss@100、最後一步的 loss、steps/s、峰值記憶體 |
| `eval_to_runs.py` | 把一次 `lerobot-eval` 的 `eval_info.json` 轉成 `results/runs.csv` 的列 |
| `r_progress.py` | 依佇列狀態重寫 `results/R_progress.md` |
| `r_tables.py` | 從 `runs.csv` 與 `R_configs.csv` 產生報告用的表格 |
