# 課程專題（Meta-World）的 Claude Code prompts

> 機器學習課程期末專題的支線，不屬於階段 0／1／2。
> 下面是使用者 2026-12-06 在機器 A（`DAL-WorkStation-9950X`）給的 prompt 原文，未修改。

## Prompt K｜K 階段：模擬器、資料集、訓練、評估的煙霧測試

```text
你在機器 A（DAL-WorkStation-9950X） 裡工作。先讀 CLAUDE.md 和 machines/DAL-WorkStation-9950X.md。

這次做的是一條支線：機器學習課程的期末專題，不是階段 1 或階段 2。
我已決定要做，所以 CLAUDE.md §4 的閘門不適用於這條支線；其餘規則（§3、§5、§6、§7 與 §8 的量測方式）全部照舊。
專題內容：用 Meta-World 模擬資料集 lerobot/metaworld_mt50，比較「狀態向量基線／從零訓練的影像策略／微調 SmolVLA」
在不同示範數量下的任務成功率。
這份 prompt 只做第一段（K 階段）：確認模擬器、資料集、訓練、評估四件事在這台都跑得起來，並量出時間。不做正式實驗。

範圍限制
- 新增的東西只放在 course_ml/ 底下（scripts、results、env、samples、outputs）。
- 不修改 CLAUDE.md、STAGE0_PROMPTS.md、results/、machines/、env/、scripts/ 裡既有的檔案。
  scripts/ 裡的工具可以直接拿來用（例如 train_with_mem.py、parse_train_log.py），不要改它們。
- 不動名為 lerobot 的 conda 環境：它是階段 0 的參考環境，機器 B 要和它對齊。
- 不把任何東西推上 Hub；commit 只在本機，push 之前先問我。

照下面的順序做。每一步做完先回報（目的、實際看到什麼、代表什麼），等我說繼續再做下一步。

K0 現況盤點（只讀，不改任何東西）
- git status、目前分支、最近一個 commit。
- source scripts/env_a.sh 之後，lerobot 與 torch 的版本是否和 machines 文件寫的一樣。
- / 與 /mnt/c 的可用空間；~/vla-work 各子資料夾的大小；HF 快取裡已經有哪些模型和資料集。
- nvidia-smi 的基準用量，有沒有其他程式在用 GPU。

K1 工作區與環境
- 建立 course_ml/，把這份 prompt 的原文存成 course_ml/PROMPTS.md。
- 查已安裝的 lerobot 0.7.0 有哪些 extras，確認 Meta-World 用的那個叫什麼（以實際查到的為準），
  以及它會多裝或改動哪些套件。先把結果給我看。
- 另建一個 conda 環境 lerobot-mw：lerobot、torch、torchvision 的版本要和 lerobot 環境完全相同，再加上 Meta-World 的 extra。
  用複製環境還是重新安裝，說明你的選擇和理由。
- 寫 course_ml/env_mw.sh：內容比照 scripts/env_a.sh，只把啟用的環境換成 lerobot-mw。之後 K 階段的指令都從它開始。
- 驗證並貼出：torch 版本、torch.cuda.is_available()、lerobot 版本、metaworld／mujoco／gymnasium 版本、pip check 的結果。
- 比對兩個環境的 pip freeze，列出不同的套件。新環境的 pip freeze 存到 course_ml/env/DAL-WorkStation-9950X_mw.txt。

K2 模擬器與影像輸出（先做這步，再決定要不要下載資料）
- 用 LeRobot 建立 Meta-World 環境的方式（以安裝版本的程式碼為準，告訴我你看的是哪個檔案），
  建立一個任務（例如 pick-place-v3，名稱以實際可用的為準），reset 後用隨機動作走 100 步。
- 貼出：observation 的每個 key／shape／dtype、action space、一集最多幾步、info 裡代表成功的欄位叫什麼。
- MuJoCo 輸出影像要靠 MUJOCO_GL 選繪圖後端；這台是 WSL2，哪個能用還不知道。
  依序試 egl、glfw、osmesa，回報每一個能不能輸出 480×480 的影像、每秒幾張。能用的那個寫進 course_ml/env_mw.sh。
- 存一張輸出的影像到 course_ml/samples/sim_frame.png。
- 如果三個後端都要用 apt 安裝東西才能用，停下來告訴我要裝什麼（CLAUDE.md §6 第 4 條）。
- 向我說明：action 的 4 維各是什麼、範圍多少；observation 裡哪一部分是影像策略會用的，哪一部分是狀態向量。

K3 資料集探測（還不做完整下載）
- 查 lerobot/metaworld_mt50 的總大小、檔案數、檔案怎麼分（只查不下載），和目前可用空間一起告訴我。
- 下載位置沿用 env 腳本設定的 HF_HOME，先印出實際會存到哪個路徑。
  這是公開資料集，不需要登入；如果被要求登入就停下來。
- 查這版的 LeRobotDataset 能不能只載入少數幾集（例如前 3 集）而不必下載全部。可以的話只載這幾集，回報實際下載了多少。
- 參考 scripts/probe_dataset.py 的做法寫 course_ml/scripts/probe_metaworld.py，印出：episode 數、frame 數、fps、
  每個 feature 的 key／shape／dtype／names、任務文字有哪些、每個任務幾集、第一筆 action、action 每一維的統計。
- 向我說明三件事：
  (1) 資料集的 action、state 和 K2 模擬器的是否對得上；
  (2) 有沒有 39 維的 observation.environment_state，它對應 K2 的哪個 observation；
  (3) 每集的物件與目標位置是固定的還是每集不同（LeRobot 文件寫這份資料是固定位置加 one-hot 任務向量，以實際資料為準）。
- 做完停下來。完整下載超過 20 GB，要我明確同意才做（CLAUDE.md §6 第 10 條）。

K4 完整下載（我同意後才做）
- 在 tmux 裡下載，輸出導到 ~/vla-work/logs/ 底下的 log 檔，中斷後要能續傳。告訴我用哪一行指令看進度。
- 下載完驗證：episode 數與 frame 數是否等於資料集卡片寫的 2,500 與 204,806；回報花了多久、快取實際佔多少空間。

K5 SmolVLA 訓練煙霧測試
- 設定比照 A3：從 lerobot/smolvla_base 微調、2000 步、batch size 16、seed 1000、不推 Hub，
  用 scripts/train_with_mem.py 執行，輸出到 course_ml/outputs/k5_smolvla。
- 這個資料集只有一台相機，key 和 A3 的不同，rename_map 要重新確認。
  先用 --help 確認每個旗標，把完整指令給我看過再跑。
- LeRobot 的 Meta-World 文件範例用的是 --policy.type=smolvla 加 --policy.load_vlm_weights=true，那是另一種起點。
  這一步用 --policy.path=lerobot/smolvla_base；向我說明兩者差在哪。
- 記錄欄位照 CLAUDE.md §8，另外回報 data_s：讀資料有沒有變成瓶頸。
  和 A3 的數字並排比較（steps/s、nvidia-smi 峰值、max_memory_reserved）。

K6 評估煙霧測試
- 用 K5 的 checkpoint 跑 lerobot-eval：2 個任務 × 各 5 集。先確認旗標、給我看指令再跑。
- 只訓練 2000 步，成功率預期接近 0，這不算失敗。這一步要確認的是：評估流程能跑完、每集花幾秒
  （用 perf_counter 或 lerobot-eval 自己的統計，不要用 log 時間戳）、每集走幾步、結果檔存在哪裡、裡面有哪些欄位。
- 回報評估時的 GPU 記憶體，以及 --eval.batch_size 大於 1（同時跑多個環境）在這台可不可行。

K7 收尾
- 寫 course_ml/results/<日期>_k_smoke.md：K1–K6 的結論、完整指令、log 原文、
  和 LeRobot 文件或 CLAUDE.md §5 不一致的地方、你不確定的地方。
- 最後給一張表：繪圖後端與每秒張數、資料集大小與下載時間、SmolVLA 的 steps/s 與峰值記憶體、評估每集秒數。
- 用這些數字估算兩件事並寫出算式：(1) 訓練 20,000 步要多久；(2) 評估 10 個任務 × 每個 20 集要多久。
- commit course_ml/（不含 outputs、資料集、checkpoint），不要 push。
```

## Prompt T｜T 階段：正式訓練

> 使用者 2026-12-10 在機器 A 給的 prompt 原文，未修改。

```text
你在機器 A 的 WSL2 裡工作，分支 course-ml。先讀 CLAUDE.md 和 course_ml/results/2026-12-06_k_smoke.md。
這是課程專題支線的 T 階段（正式訓練）。範圍限制和 course_ml/PROMPTS.md 開頭寫的相同，把這份 prompt 接在該檔後面。
這一階段我要學會訓練的完整流程。每一步做完先回報，等我說繼續；標「問我」的地方要等我回答後再批改，不要先給答案。

T0 匯出給組員的檔案
- 寫 course_ml/scripts/export_state.py：從 lerobot/metaworld_mt50 讀出每一幀的 observation.environment_state（39 維）、
  action（4 維）、episode_index、frame_index、task_id，存成一個壓縮的 npz，放 course_ml/data/。
  不要解碼影像欄位：先查清楚怎麼跳過，並告訴我你用的方法。
- 另存 course_ml/data/episodes.csv：每集一列（episode_index、task_id、任務名稱、幀數）。
- 驗證幀數 204,806、集數 2,500；回報兩個檔案的大小。
- 依 K2 的結論和 metaworld 的原始碼，向我說明 39 維各是什麼，哪幾維是目標位置。
- 這兩個檔要進 git；確認 .gitignore 沒有擋掉它們。

T1 讀懂一次訓練（不跑新的訓練，只用 K5 留下的輸出）
- 用 K5 的 log、train_config.json 和 checkpoint，帶我走過訓練迴圈的一步：
  取一個 batch → 前處理 → 模型算出 loss → 反向傳播 → optimizer 更新 → 學習率排程。
  每個環節指出 LeRobot 0.7.0 裡對應的檔案與行號。
- 解釋 log 一行裡的每個欄位：step、smpl、ep、epch、loss、grdn、lr、data_s、updt_s、step_s、mem_gb。
- 實際取出一個 batch（batch size 2），印出每個 key 的 shape，說明 action 為什麼是 (2, 50, 4)。
- 說明 SmolVLA 的 loss 在算什麼，給一個最短、可直接執行的例子和它的輸出。
- 說明這次哪些參數有訓練、哪些被凍結，log 裡的 100M 與 450M 各是怎麼來的。
- 問我 5 題，確認我看懂了；我答完你再批改。
```

## Prompt R｜R 階段：正式實驗

> 使用者 2026-12-11 在機器 A 給的 prompt 原文，未修改。

```text
你在機器 A 工作，分支 course-ml。先讀 CLAUDE.md、course_ml/results/2026-12-06_k_smoke.md、course_ml/PROMPTS.md。
這是課程專題支線的 R 階段：把正式實驗跑完。把這份 prompt 接在 course_ml/PROMPTS.md 後面。
另有一個 Claude Code 視窗在同一個資料夾負責教我，它只寫 course_ml/learn/；不要動那個資料夾。

工作方式（和 K、T 階段不同）
- 這一階段不用每步等我說繼續。照順序做完；只有遇到「停止條件」才停下來回報。
- 我的決定都寫在下面。沒寫到、而且會影響結果能不能互相比較的事，停下來問，不要自己決定。
- 所有訓練與評估都排進一支佇列腳本，在 tmux 裡執行，一次只跑一個 GPU 工作。
  腳本要能續跑：已有完成標記的設定直接跳過。原因：這台可能重開機，你的對話也可能中斷。
- 每完成一個設定：把結果寫進結果表、更新 course_ml/results/R_progress.md
  （一行一個設定：狀態、成功率、花費時間）、commit（不 push）。

已定的實驗設定
- 任務 10 個：reach、button-press、drawer-open、door-open、bin-picking、hammer、box-close、pick-place、assembly、shelf-place
  （都加 -v3）。先對 course_ml/data/episodes.csv 確認名稱、確認每個任務有 50 集；對不上就停。
- 示範數 N = 10、25、50：每個任務取 episode_index 最小的前 N 集。
  清單存成 course_ml/data/splits.csv（task、n_demos、episode_index），這份要給組員用。
- 動作裁到 [-1, 1] 再訓練。
- 模型：(a) SmolVLA，從 course_ml/outputs/smolvla_base_mw 微調；(b) ACT，從零訓練（旗標以 --help 為準）。
  兩者都是「一個模型同時學 10 個任務」。
- 訓練：batch size 16。SmolVLA 20,000 步；ACT 的步數見 R2。每 10,000 步存一次 checkpoint。
- 評估：用最後一個 checkpoint，10 個任務 × 每個 20 集，--eval.batch_size=5、--seed=1000，每集上限 500 步。
- 訓練 seed：1000、1001、1002。

R0 準備資料
- 做一份只含這 10 個任務、動作已裁切的本機資料集（500 集）。
  先查 LeRobot 0.7.0 有沒有現成的資料集編輯工具；沒有就用 LeRobotDataset 的建立 API 重寫。
- 驗證：集數 500、每任務 50；裁切後 action 的最大最小值；任務文字和模擬器給的句子逐一比對；
  隨機抽 3 集，比對影像與狀態和原資料集相同。
- 時間盒 3 小時。做不出來就改用原資料集加「只選這些集」的旗標、不裁切，並在 R_progress.md 第一行寫明。
- 給組員 B 的狀態檔照同樣規則更新：多存一個裁切後的 action 欄位，原本的保留。

R1 第一個設定與健康檢查
- SmolVLA、N=50、seed 1000：先跑 200 步確認指令，再完整訓練並評估。
- 健康檢查：4 個 easy 任務（reach、button-press、drawer-open、door-open）合計 80 集，
  如果一集都沒成功，停下來回報，不要繼續排後面的設定。

R2 ACT 的速度與步數
- ACT、N=50 跑 2,000 步，量 steps/s 與記憶體（記錄方式同 K5）。
- ACT 的正式步數 = 讓訓練時間約等於 SmolVLA 20,000 步的時間，取整到千位，上限 100,000。
  把算式寫進 R_progress.md，之後所有 ACT 設定都用這個步數。

R3 佇列順序
1. seed 1000：SmolVLA N=50（R1 已完成）→ ACT N=50 → SmolVLA N=10 → SmolVLA N=25 → ACT N=10 → ACT N=25
2. seed 1001：同樣六個
3. seed 1002：同樣六個
每個設定評估完，刪掉中途的 checkpoint 與 training_state，只留最後的 pretrained_model。

R4 結果表
- course_ml/results/runs.csv，一列是「模型 × N × seed × 任務」，
  欄位：model、n_demos、train_seed、task、n_success、n_episodes、who、date、note。
  由 eval_info.json 轉出，轉檔程式放 course_ml/scripts/。
- 每個設定另外記：完整指令、steps/s、max_memory_reserved、訓練總時間、loss@100 與最後一步的 loss。

停止條件（停下來，把現況寫進 R_progress.md，等我）
- R1 的健康檢查沒過。
- 訓練出現 NaN，或 loss 沒有下降。
- I/O error、segfault，或同一個指令兩次的錯誤不一樣（CLAUDE.md §3）。
- C 槽可用空間低於 100 GB。
- nvidia-smi 顯示有別的程式佔用 GPU 超過 2 GB。
- 需要改 LeRobot 套件原始碼、動系統層，或偏離上面「已定的實驗設定」。

seed 1000 的六個設定跑完時，寫 course_ml/results/R_seed1000.md：
一張「模型 × N」的平均成功率表、各任務成功率表、每個設定的時間，以及你不確定的地方。
```

## Prompt S（檢查與評估部分）｜S 階段：S0 檢查、D 資料夾、S1 評估

> 使用者 2026-12-13 在機器 A 給的 prompt 原文，未修改。同一時間另一個 Claude Code 視窗負責 S 階段的訓練佇列（S2–S4），那份 prompt 不在這一節。

```text
你在機器 A  裡工作，分支 course-ml。先讀 CLAUDE.md、course_ml/PROMPTS.md、course_ml/results/R_all_seeds.md。
這是課程專題支線的 S 階段（檢查與評估部分）。把這份 prompt 接在 course_ml/PROMPTS.md 後面。
另一個 Claude Code 視窗正在同一個資料夾跑訓練佇列（S2–S4）。規則：
- 不啟動任何訓練，不動它的 tmux 與 course_ml/outputs/s 以外它產生的東西。
- 評估可以跑（GPU 約 2 GB），一次只跑一個評估。
- 只 commit 自己產生的檔案（git add 指定路徑）。評估結果寫進 course_ml/results/S1_runs.csv（欄位同 runs.csv），不要改 runs.csv。
- 不用每步等我；每做完一項就回報，遇到下面寫「停下來」的地方才停。

S0 兩項檢查（不用 GPU）
- 用資料集的成功欄位，列出這 500 集裡最後沒有成功的示範
  （episodes.csv 顯示 box-close 有 7 集、door-open 有 2 集走滿 500 步）。只回報，不重訓。
- 從 18 份 eval_raw 整理「每個任務 × 每個評估位置（第 1–20 集）」在 18 個設定中成功幾次，存成 results/S0_per_episode.csv。
  已知 drawer-open 有 7 個位置 18 個設定全失敗、9 個全成功；reach 有 9 個位置從未成功。
  對這兩個任務：把 20 個評估位置的起始畫面各存一張圖，印出模擬器在這些位置的物體與目標座標，
  和訓練示範的座標範圍比較；並說明第 k 集對應到哪一個 reset seed。
- 寫 results/S0_checks.md。

D 整理要放 Google Drive 的資料夾（S0 做完就做）
- 建一個資料夾，放在 Windows 檔案總管打得開的位置（告訴我完整路徑）。這是 CLAUDE.md「不放 /mnt/c」的例外，我同意。
- 結構：
  01_videos/<模型>_n<N>_s<seed>/<任務>/ep<兩位數編號>_<success 或 fail>.mp4
  01_videos/index.csv（模型、N、seed、任務、第幾集、reset seed、成功與否、影片相對路徑）
  02_figures/（S0 的起始畫面圖、B 的 demo_count_curve.png）
  03_report/、04_slides/（空資料夾，給組員用）
  README.txt（每個資料夾放什麼、檔名怎麼讀、lerobot-eval 每個任務只錄前 10 集）
- 影片先放：SmolVLA 與 ACT 的 N=10、50，seed 1000，全部 10 個任務。成功與否從 eval_raw 對應。
- 用複製，不要搬移原始輸出。回報檔案數與總大小；超過 5 GB 就停下來問我要不要縮減。
- 我會自己把這個資料夾上傳到 Google Drive，你不用處理上傳。

S1 縮短每次連續執行的步數（只評估）
- 對象：N=50 的 6 個 checkpoint（SmolVLA、ACT 各 3 個 seed）。
- ACT 的 n_action_steps 由 100 改 25；SmolVLA 由 50 改 10。
  先確認評估時能不能覆寫這個設定、旗標叫什麼；不能就停下來回報。
- model 欄：act_nas25、smolvla_nas10。回報每個設定的評估時間。
- 這 6 個評估的影片也照 D 的規則加進 01_videos，並更新 index.csv。
- 寫 results/S1_action_steps.md：和 R 階段同一批 checkpoint 的原始結果逐任務並排，
  特別列出 drawer-open 與 reach 那些「從未成功」的位置有沒有變化。
```

## Prompt S（訓練部分）｜S 階段：S2–S4 訓練佇列

> 使用者 2026-12-13 在機器 A 給的 prompt 原文，未修改。同一時間另一個 Claude Code 視窗負責 S 階段的檢查與評估（S0、D、S1），那份 prompt 在上一節。

```text
你在機器 A 裡工作，分支 course-ml。先讀 CLAUDE.md、course_ml/PROMPTS.md、course_ml/results/R_all_seeds.md。
這是課程專題支線的 S 階段（訓練部分）。把這份 prompt 接在 course_ml/PROMPTS.md 後面。
工作方式、佇列（tmux、可續跑、一次一個 GPU 訓練）、停止條件、同步到 course_ml_2026 的方式，都和 R 階段相同，只改兩點：
- 另一個 Claude Code 視窗會在同一個資料夾做檢查與評估（S0、S1），GPU 約用 2 GB。
  所以「其他程式佔用 GPU」的停止門檻由 2 GB 改成 5 GB。
- 你只 commit 自己產生的檔案（git add 指定路徑）。結果寫進 runs.csv；另一個視窗寫 S1_runs.csv，不要動它。
這一階段因為有別的工作同時在跑，steps/s 與時間只記錄、不拿來和 R 階段比較。
資料集、10 個任務、splits、評估方式（每任務 20 集、--seed=1000、--eval.batch_size=5）不變。

S2 預訓練有沒有幫助
- SmolVLA，只保留視覺語言模型的權重，動作頭隨機初始化
  （K 階段報告裡 --policy.type=smolvla 加 --policy.load_vlm_weights=true 的那條路）。
- 先把它的設定和 smolvla_base_mw 的 config 逐項比對：除了「動作頭與投影層的初始權重」以外都要相同
  （chunk_size、n_action_steps、凍結哪些部分、學習率與排程、影像大小）。把比對表給我看；對不齊的項目停下來問。
- N=10、50 × seed 1000、1001、1002，20,000 步、batch 16。model 欄：smolvla_noexpert。

S3 訓練步數夠不夠
- N=50、seed 1000 各一次：SmolVLA 60,000 步（每 20,000 步存 checkpoint）、ACT 147,000 步（每 49,000 步存）。
  每個 checkpoint 都評估。model 欄：smolvla_long、act_long，note 欄寫步數。
- 學習率排程會依總步數縮放，所以這裡的第一個 checkpoint 和 R 階段的結果不是同一條件，報告裡要寫明。

S4 X-VLA
- 從 lerobot/xvla-base 微調，用 CLAUDE.md §5 的官方建議設定，batch size 8。
  輸入清單的問題照 K5 對 SmolVLA 的做法處理。
- 步數：先跑 2,000 步量 steps/s 與 max_memory_reserved。量的時候確認另一個視窗沒有在評估
  （看 nvidia-smi 與 tmux），再照 R2 的規則定步數（訓練時間對齊 R 階段 SmolVLA 20,000 步的 4,149 秒）。
  max_memory_reserved 超出 24 GB 就停。
- 第一個設定（N=50、seed 1000）評估完，10 個任務合計成功率低於 10% 就停下來回報。
- N=10、25、50 × seed 1000、1001、1002，共 9 個設定。
  順序：seed 1000 的 N=50、10、25 → seed 1001 → seed 1002。model 欄：xvla。

佇列順序：S2 → S3 → S4。每個階段跑完寫 course_ml/results/S<編號>_*.md（表格、觀察、不確定的地方）。
全部完成後寫 S_summary.md，回答三個問題，每題附數字，分不出差別就直接寫分不出：
(1) 動作頭的預訓練有沒有幫助，在 N=10 與 50 是否不同；
(2) 加長訓練有沒有改善；
(3) X-VLA 的曲線形狀和 SmolVLA 是否相同。
```

## S1 之後的追加指示（檢查與評估部分）｜S5：第 0 幀修正後重評

> 不是完整的 prompt，是使用者 2026-12-14 在對話中的回覆。前一則訊息是 Claude Code 在 S1 報告（`results/S1_action_steps.md`）最後的提問：「要不要我另寫一個不改 LeRobot 套件的評估程式，讓第 0 幀位置正確，再用 R 的原設定重新評估 N=50 的 6 個 checkpoint？」

```text
請問目前你這個session的任務全部完成了嗎，有需要push到github上面的嗎，先更新進度再寫評估程式。
```

Claude Code 的理解：S5 = 不修改 LeRobot 套件原始碼，在自己的程式裡讓 reset 之後第 0 幀的物體與目標位置正確，再用 R 的原設定（ACT `n_action_steps=100`、SmolVLA 50）重評 R 階段 N=50 的 6 個 checkpoint。評估規則照 Prompt S（檢查與評估部分）：一次只跑一個評估、不動另一個視窗的東西、結果不寫進 `runs.csv`。push 仍然先問使用者。
