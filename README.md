# ML 期末專題：預訓練機器人模型微調 vs 從零訓練，示範資料要多少才夠？

資料是 Meta-World 模擬手臂的示範（Hugging Face 上的 `lerobot/metaworld_mt50`）。比較三類做法在每個任務 10、25、50 條示範時的任務成功率：

- ① 狀態向量基線（kNN、線性模型、MLP）：成員 B
- ② 從零訓練的影像策略（ACT）：成員 A
- ③ 微調預訓練模型 SmolVLA：成員 A

這份 README 由成員 A 建立，B、C 可以補上自己的部分。

## 資料夾

| 路徑 | 負責 | 內容 |
|---|---|---|
| `train_vla/` | 成員 A | ②③ 的資料準備、訓練、評估與結果整理程式，說明見 `train_vla/README.md` |
| `baseline/` | 成員 B | ① 的程式（由 B 建立） |
| `analysis/` | 成員 C | 畫圖與分析程式（由 C 建立） |
| `data/` | 共用 | `splits.csv`：每個任務在 N=10、25、50 時用哪幾集（A、B 用同一份）。`metaworld_mt50_state.npz`：每一幀的 39 維狀態、4 維動作（含裁到 [-1, 1] 的 `action_clipped`）與索引。`episodes.csv`：每集一列的索引 |
| `results/` | 共用 | `runs.csv`：結果表，一列是一次「模型 × 示範數 × seed × 任務」的評估，欄位是 model、n_demos、train_seed、task、n_success、n_episodes、who（填 A、B、C）、date、note。A 的其他結果檔見下一節 |

A 的其他檔案也放在根目錄：`env_mw.sh`（載入 A 的訓練環境）、`env/`（訓練環境的套件清單）、`samples/`（模擬器畫面範例）、`PROMPTS.md`（A 給 Claude Code 的各階段指示原文）、`report_draft_A.md`（期末報告 ②③ 段落與訓練設定表的草稿，數字用第 0 幀修正後的評估）。

整個專題的每週進度：`weekly_progress_2026-12-15.md`（第 2 次 weekly progress 的精簡版）。

## results/ 裡 A 的檔案

| 檔案 | 內容 |
|---|---|
| `R_all_seeds.md` | ②③ 三個 seed 的總表：成功率、各任務結果、每個設定的時間、不確定的地方 |
| `R_seed1000.md` | seed 1000 單獨的結果（較早寫的） |
| `R_configs.csv` | 18 個設定各自的完整指令與訓練數字 |
| `R_progress.md` | 佇列跑完時的進度快照 |
| `eval_raw/` | 18 次評估的 `lerobot-eval` 原始輸出（`eval_info.json`），檔名是設定名稱，例如 `act_n25_s1002.json` 是 ACT、N=25、訓練 seed 1002 |
| `S0_checks.md` | S0 檢查：資料集裡沒成功的 9 條示範、每個評估位置在 18 個設定中成功幾次、評估環境第 0 幀物體位置錯誤（5 個任務） |
| `S0_per_episode.csv`、`S0_positions.csv`、`S0_stale_frame0.csv` | S0 的逐集表：每個任務 × 評估位置的成功次數；drawer-open 與 reach 的物體／目標座標；10 個任務第 0 幀的位置偏移 |
| `S1_action_steps.md` | S1：同一批 N=50 checkpoint，評估時縮短每段執行的動作數（ACT 100 → 25、SmolVLA 50 → 10），和 R 逐任務、逐集比較 |
| `S1_runs.csv`、`eval_raw_s1/` | S1 的結果表（欄位同 `runs.csv`，model 欄是 `act_nas25`、`smolvla_nas10`）與 6 份 `eval_info.json` 原檔。S1 依 A 的指示不寫進 `runs.csv`（模型和 R 相同，只改了評估設定） |
| `S_summary.md` | S 階段總結：回答三個問題（動作頭的預訓練有沒有幫助、加長訓練有沒有改善、X-VLA 的曲線形狀和 SmolVLA 是否相同），每題附第 0 幀修正前後的數字 |
| `S2_noexpert.md` | S2：SmolVLA 的動作頭隨機初始化（`smolvla_noexpert`），N=10、50 × 3 個 seed，和 R 比較 |
| `S3_long_training.md` | S3：N=50、seed 1000 的 SmolVLA 練到 60,000 步、ACT 練到 147,000 步，看加長訓練有沒有改善 |
| `S4_xvla.md` | S4：微調 X-VLA（`lerobot/xvla-base`），N=10、25、50 × 3 個 seed，含第 0 幀修正前後的結果 |
| `S_progress.md`、`S_configs.csv` | S2–S4 佇列的進度表，以及每個設定的完整指令與訓練數字 |
| `eval_raw_s2/`、`eval_raw_s3/`、`eval_raw_s4/` | S2、S3、S4 原本評估（第 0 幀修正前）的 `eval_info.json` 原檔。這三個階段的結果也寫進 `runs.csv`，model 欄是 `smolvla_noexpert`、`smolvla_long`、`act_long`、`xvla` |
| `S5_frame0_fix.md` | S5：修正評估環境的第 0 幀錯誤（不改 LeRobot 套件），用 R 的原設定重評同一批 N=50 checkpoint，和 R、S1 並排比較；含 SmolVLA 重評雜訊的估計。第 11 節：S2、S3 的 12 個 checkpoint 與 R 的 SmolVLA N=10 也用修正版重評。第 12 節：R 的 18 個設定與 S4 的 X-VLA 9 個設定全部有修正後的數字，三個模型修正後的學習曲線 |
| `S5_runs.csv`、`eval_raw_s5/`、`S5_frame0_check.csv` | S5 的結果表（欄位同 `runs.csv`；model 欄是 `act_f0fix`、`smolvla_f0fix`，第 11 節加上 `smolvla_noexpert_f0fix`、`smolvla_long_f0fix`、`act_long_f0fix`，S3 的 note 欄是 `steps=<步數>`；第 12 節加上 `xvla_f0fix`）、39 份 `eval_info.json` 原檔、修正前後的環境比較表。同樣不寫進 `runs.csv` |
| `2026-12-06_k_smoke.md` | K 階段：模擬器、資料集、訓練、評估的煙霧測試 |
| `2026-12-11_r0_dataset.md` | R0：10 個任務的本機資料集與示範數清單 |

## 路徑的寫法

- A 的文件與程式以 A 本機的 `vla-bringup` 為根目錄，所以路徑前面多一層 `course_ml/`。例如 `course_ml/results/runs.csv` 就是這個 repo 的 `results/runs.csv`。
- 2026-12-13 把 A 的程式從 `scripts/` 移到 `train_vla/`。較早的文件與紀錄（`PROMPTS.md`、`R_seed1000.md`、`R_progress.md`、K 與 R0 的文件）保留原樣，裡面寫的 `course_ml/scripts/` 就是現在的 `train_vla/`。
