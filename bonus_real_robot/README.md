# 【加分項目】真實機器人資料：JetArm 與 SO-101

> **加分項目，不屬於主要實驗（Meta-World）。** 由成員 A 負責。
> **2026-12-14 19:15 全部跑完**：57 個工作（54 個正式、3 個對照）都完成、0 個失敗；JetArm N=10／25 的 18 個模型另外在 26 集上驗證。

## 問的問題

和主專題同一個問題，換成真實機器人資料：微調預訓練模型（X-VLA、SmolVLA）和從零訓練（ACT），在 N=10／25／50 條示範時誰比較好、差多少。
主專題用模擬器裡的成功率；真實資料沒有模擬器，所以這裡先用**離線驗證**（見下面「驗證方式」），實機成功率之後在實驗室的 JetArm 上量，任務設計見 [`JetArm_實機10任務設計.md`](JetArm_實機10任務設計.md)。

## 資料

| 資料集 | 手臂 | 內容 | N 怎麼選 | 驗證集 |
|---|---|---|---|---|
| [`DevanshL/jetarm_color_sort`](https://huggingface.co/datasets/DevanshL/jetarm_color_sort) | Hiwonder JetArm（5 個關節＋夾爪） | 51 集、8,257 幀、20 fps；1 種任務：把指定顏色的方塊放到放置區（紅、綠、藍各 17 集，指令有 21 種說法）；1 台相機 | 三種顏色平均分配（10＝4+3+3、25＝9+8+8、50＝17+17+16），巢狀（10 ⊂ 25 ⊂ 50） | 第 42 集（N=50 只剩這集沒用到）；N=10／25 另外用 N=25 沒用到的 26 集 |
| `local/so101_rc5`：合併 RoboColosseum 的 5 個 SO-101 資料集（`so101-stack-bowls`、`so101-remove-screwdriver`、`so101-upright-bottle`、`so101-cube-drawer`、`so101-stack-cubes`） | SO-101（5 個關節＋夾爪，和 JetArm 同級的低成本手臂） | 500 集、164,818 幀、30 fps；5 個任務；2 台相機（front、wrist，480×640） | 每個任務用固定 seed 洗牌，前 10 集留作驗證，接著取 N 集（巢狀） | 每個任務洗牌後的前 10 集，共 50 集（不參與任何訓練） |

JetArm 是實驗室有的手臂，結果可以上實機驗證；SO-101 的資料多 10 倍、任務多 5 倍，用來交叉比對。

## 設定

- **機器 B**：實驗室的 AMD AI server，4 張 Radeon AI PRO R9700（32 GB，ROCm）。一張卡一次跑一個工作。（「機器 B」不是成員 B。）
- 環境：lerobot 0.7.0、torch 2.13.0+rocm10.0.0，完整清單在 `env/machineB_20261214.txt`。
- 模型：

| 模型 | 起點 | batch | 精度 | 備註 |
|---|---|---|---|---|
| X-VLA | `lerobot/xvla-base` | 8 | bf16 | 全部參數都訓練；`action_mode=auto`；xvla-base 要 3 個視角，缺的用零影像補並遮罩 |
| SmolVLA | `lerobot/smolvla_base`（輸入改成各資料集的相機與狀態維度） | 16 | 預設 | 視覺編碼器照預設凍結 |
| ACT | 從零（ResNet18 用 ImageNet 權重，所以不能寫成「完全從零」） | 16 | fp32 | chunk 100 |

- **步數**：照主專題的規則「訓練時間對齊 SmolVLA 20,000 步」，用機器 B 上煙霧測試量到的速度、每個資料集各自重算：

| 資料集 | X-VLA | SmolVLA | ACT | 每個工作的訓練時間 |
|---|---|---|---|---|
| JetArm | 10,000 步（3.3 步/秒，10.6 GiB） | 20,000 步（6.5 步/秒，3.7 GiB） | 35,000 步（11.1 步/秒，2.0 GiB） | 約 50 分鐘 |
| SO-101 | 12,000 步（2.4 步/秒，12.8 GiB） | 20,000 步（4.0 步/秒，5.1 GiB） | 10,000 步（2.2 步/秒，7.8 GiB） | 約 80 分鐘 |

- seed：1000、1001、1002（只改訓練的隨機性；同一個 N 的訓練集數固定）。
- 正式工作：2 資料集 × 3 模型 × 3 個 N × 3 seed = 54 個，加上 3 個對照（SO-101 的 ACT 跑 20,000 步，見「注意事項」）。

## 驗證方式（離線）

在驗證集上每隔幾幀讓模型預測一段動作，取前 10 步（三個模型的 chunk 長度不同，只比共同的前 10 步），和資料集裡人實際的動作比：

- **nMAE** ＝ 平均絕對誤差 ÷ 資料集動作的標準差。沒有單位，JetArm 和 SO-101 可以放在一起看；越小越好。只算資料集裡有在動的維度（JetArm 的第 5 個關節整個資料集都不動）。
- 取樣：JetArm 第 42 集每幀都取（137 個樣本）；JetArm 26 集每 4 幀取 1 幀（994 個樣本）；SO-101 每 15 幀（0.5 秒）取 1 幀（1,109 個樣本）。
- 這是「動作預測得準不準」，**不是成功率**。

## 結果（nMAE 平均 ± 標準差（seed 數），越小越好）

標準差用 n − 1 算。原本的驗證集：

| 資料集 | 模型 | N=10 | N=25 | N=50 |
|---|---|---|---|---|
| JetArm | ACT | 0.162 ± 0.005 (3) | 0.138 ± 0.005 (3) | 0.131 ± 0.006 (3) |
| JetArm | SmolVLA | 0.181 ± 0.004 (3) | 0.145 ± 0.005 (3) | 0.132 ± 0.004 (3) |
| JetArm | X-VLA | 0.177 ± 0.014 (3) | 0.148 ± 0.010 (3) | 0.149 ± 0.008 (3) |
| SO-101 | ACT | 0.194 ± 0.020 (3) | 0.171 ± 0.016 (3) | 0.155 ± 0.011 (3) |
| SO-101 | ACT，20,000 步（對照） | 0.204 (1) | 0.173 (1) | 0.147 (1) |
| SO-101 | SmolVLA | 0.117 ± 0.001 (3) | 0.110 ± 0.000 (3) | 0.107 ± 0.001 (3) |
| SO-101 | X-VLA | 0.134 ± 0.002 (3) | 0.117 ± 0.001 (3) | 0.112 ± 0.001 (3) |

JetArm 26 集驗證（N=50 只剩第 42 集沒用到，所以只有 N=10、25）：

| 模型 | N=10 | N=25 |
|---|---|---|
| ACT | 0.184 ± 0.007 (3) | 0.141 ± 0.005 (3) |
| SmolVLA | 0.155 ± 0.002 (3) | 0.144 ± 0.001 (3) |
| X-VLA | 0.204 ± 0.005 (3) | 0.172 ± 0.007 (3) |

每個工作的訓練數字、loss、峰值顯存、逐維誤差在 [`results/summary.md`](results/summary.md)。

## 判讀與注意事項

1. **SO-101：預訓練模型在每個 N 都明顯比 ACT 準。** SmolVLA 最低（N=10→50：0.117→0.107），X-VLA 次之（0.134→0.112），ACT 最高（0.194→0.155）。兩個預訓練模型只用 N=10，就比 ACT 用 N=50 還準。N 變大時差距縮小：SmolVLA 和 ACT 的差距從 0.077 縮到 0.048。
   - **差距不是因為 ACT 步數不夠。** ACT 在 SO-101 只分到 10,000 步：fp32 的 ResNet18 處理兩張 480×640 影像，在 R9700 上每步約 0.5 秒，同樣的訓練時間只看到 SmolVLA 一半的樣本。對照組把 ACT 加倍到 20,000 步（seed 1000），和同一個 seed 的 10,000 步比，N=10／25／50 從 0.215／0.190／0.167 降到 0.204／0.173／0.147，只進步 0.011–0.020，離 SmolVLA 還差 0.04–0.09、離 X-VLA 還差 0.04–0.07。對照組只有 1 個 seed。
   - SmolVLA 的預訓練資料主要是 SO-100 社群資料集，和 SO-101 很接近，它在這裡的優勢有一部分可能來自這點。
2. **JetArm：以 26 集驗證為準，結論和只用第 42 集時不同。**
   - N=10 是 SmolVLA 最準（0.155），ACT 0.184，X-VLA 0.204。N=25 是 ACT（0.141）和 SmolVLA（0.144）差不多，X-VLA 0.172。
   - 只用第 42 集時，N=10 反而是 ACT 最準（ACT 0.162、SmolVLA 0.181）。同一批模型換驗證集，排名就反過來，所以單集的結果不可靠。N=50 只剩這 1 集可以驗證，JetArm N=50 的比較只能當參考。
   - X-VLA 在 JetArm 兩個 N 都最差。可能的原因（未驗證）：JetArm 只有 1 台相機，xvla-base 要 3 個視角，另外 2 個用零影像補；時間對齊後只訓練 10,000 步；JetArm 的動作是 6 個舵機的位置，和 X-VLA 預訓練的資料差很多。
3. **整體**：預訓練的好處在資料少時最明顯（SO-101 每個 N、JetArm N=10），N 變大後差距縮小（JetArm N=25 的 ACT 和 SmolVLA 差不多）。主專題 Meta-World 修正評估後，N=50 是 ACT（82.0%）明顯高於 SmolVLA（60.7%），方向和 SO-101 不同；兩邊的指標不同（模擬成功率、離線動作誤差），報告裡要分開討論，不能直接比數字。
4. 跨 seed 的穩定度：SO-101 的預訓練模型標準差 ≤ 0.002，ACT 是 0.011–0.020。
5. 離線 nMAE 低不代表實機成功率高；最後要以 JetArm 實機的成功率為準。

## 在機器 B 上遇到的問題

- **X-VLA 在 bf16 第 2 步就變 NaN**：用 PyTorch 的 anomaly detection 定位到 `ConvolutionBackward0`，是 MIOpen（ROCm 的卷積函式庫）在 gfx1201 上 bf16 卷積的反向傳播算錯。解法是 X-VLA 的訓練和驗證都關掉 MIOpen（`NO_CUDNN=1` → `torch.backends.cudnn.enabled = False`），grad norm 和 fp32 一致。SmolVLA、ACT 開關 MIOpen 的 loss 到小數第 3 位都一樣，所以照常使用。
- RoboColosseum 的資料集在 Hub 上沒有 codebase 版本標籤，LeRobot 直接下載會拒絕；改用 `snapshot_download` 下載到本機，再用 `lerobot-edit-dataset` 合併。
- HIP 的 GPU 編號和 `rocm-smi` 的編號不一樣；用 PCI bus 對應到 sysfs 的 card（`scripts/gpu_card.py`），量顯存時才不會看錯卡。

## 檔案

| 路徑 | 內容 |
|---|---|
| `JetArm_實機10任務設計.md` | 對應主專題 10 個模擬任務的 10 個 JetArm 實機任務（物件全部 3D 列印）、示範數、評估方式 |
| `scripts/` | 機器 B 上 `~/hong-vla-work/jetarm_ml/` 的程式（`watch.sh` 在控制電腦上跑）；每個檔案開頭有說明 |
| `results/summary.md`、`summary.csv` | 所有工作的訓練數字與離線驗證結果、資料量曲線（`collect.py` 產生） |
| `results/raw/` | 每個工作的 `train.json`（loss、速度、峰值顯存）、`eval.json`（離線驗證）、`.steps`、`.status`；JetArm N=10／25 另有 `eval26.json`（26 集驗證） |
| `results/commands/` | 每個工作完整的 `lerobot-train` 指令 |
| `results/queue_history.txt` | 佇列紀錄（哪張卡、何時開始與結束） |
| `env/machineB_20261214.txt` | 機器 B 訓練環境的 `pip freeze` |

主要程式：`run_job.sh`（一個工作：等 GPU → 訓練 → 檢查 loss → 離線驗證）、`worker.sh`（一張卡一個，從 `queue/pending.txt` 拿工作）、`episodes.py`（訓練與驗證的選集）、`offline_eval.py`（離線驗證）、`eval_ext.sh`（JetArm 26 集驗證）、`collect.py`（整理結果）。`make_xvla_bases.py` 是除錯時試過的單視角設定，正式工作沒有用；`train_dbg.py` 是找 NaN 原因時用的。

## 怎麼重跑（在機器 B）

```bash
# scripts/ 的檔案放在 ~/hong-vla-work/jetarm_ml/；env_b.sh 載入 conda 環境 lerobot 與 HF 快取位置
bash setup_data.sh jetarm && bash setup_data.sh so101
python make_smolvla_bases.py
# queue/pending.txt 一行一個工作：名稱 資料集 模型 N seed 步數（X-VLA、ACT 的步數寫 auto，由煙霧測試的速度算）
#   例：jetarm_xvla_n10_s1000 jetarm xvla 10 1000 auto
tmux new-window -n worker0 'bash worker.sh 0'   # 每張 GPU 一個 worker
bash status.sh          # 看進度
python collect.py       # 整理成 results/summary.md
```

## 關於 AI 工具

程式、文件和結果整理是 Claude Code 做的：在成員 A 的控制電腦上執行，透過 SSH 操作機器 B。A 給的指示沒有放進根目錄的 `PROMPTS.md`，因為裡面有實驗室機器的連線資訊。
