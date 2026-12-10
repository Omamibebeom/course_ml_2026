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
