# 【加分項目】真實機器人資料：JetArm 與 SO-101

> **加分項目，不屬於主要實驗（Meta-World）。** 由成員 A 負責。
> 訓練佇列還在跑：這裡的結果是 **2026-12-14 中午的快照**（34 個正式工作完成、0 個失敗），跑完後會更新。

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

## 目前結果（快照，nMAE 平均 ± 標準差（seed 數））

原本的驗證集：

| 資料集 | 模型 | N=10 | N=25 | N=50 |
|---|---|---|---|---|
| JetArm | ACT | 0.159 ± 0.002 (2) | 0.136 ± 0.005 (2) | 0.128 ± 0.003 (2) |
| JetArm | SmolVLA | 0.182 ± 0.005 (2) | 0.142 ± 0.002 (2) | 0.130 ± 0.002 (2) |
| JetArm | X-VLA | 0.176 ± 0.020 (2) | 0.142 ± 0.004 (2) | 0.153 ± 0.008 (2) |
| SO-101 | ACT | 0.196 ± 0.027 (2) | 0.176 ± 0.019 (2) | 0.167 (1) |
| SO-101 | SmolVLA | 0.117 ± 0.000 (2) | 0.110 ± 0.000 (2) | 0.108 (1) |
| SO-101 | X-VLA | 0.134 ± 0.002 (2) | 0.116 ± 0.000 (2) | 0.112 ± 0.001 (2) |

每個工作的訓練數字、loss、峰值顯存、逐維誤差在 [`results/summary.md`](results/summary.md)。JetArm 26 集的驗證會在佇列跑完後一起補上。

## 判讀與注意事項（暫定）

1. **SO-101**：兩個預訓練模型在每個 N 的誤差都明顯比 ACT 低，N 越小差距越大。但有兩點要先排除：
   - ACT 在 SO-101 只分到 10,000 步：fp32 的 ResNet18 處理兩張 480×640 影像，在 R9700 上每步 0.5 秒，比 X-VLA 還慢，所以同樣的訓練時間只看到 SmolVLA 一半的樣本。佇列裡的 3 個 `so101_act20k_*`（20,000 步）用來分辨差距來自資料量還是訓練量。
   - SmolVLA 的預訓練資料主要是 SO-100 社群資料集，SO-101 和它很接近，它在這裡的優勢有一部分可能來自這點。
2. **JetArm**：三個模型差不多。只用第 42 集驗證時數字不穩：同一個 X-VLA N=10 模型，第 42 集是 0.162，26 集是 0.200。所以結論以 26 集的結果和 3 個 seed 的平均為準。
3. SO-101 的預訓練模型跨 seed 很穩（標準差 < 0.001），ACT 跨 seed 差比較多（N=10：0.215 和 0.177）。
4. 離線 nMAE 低不代表實機成功率高；最後要以 JetArm 實機的成功率為準。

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
| `results/raw/` | 每個工作的 `train.json`（loss、速度、峰值顯存）、`eval.json`（離線驗證）、`.steps`、`.status` |
| `results/commands/` | 每個工作完整的 `lerobot-train` 指令 |
| `results/queue_history.txt`、`queue_snapshot.txt` | 佇列紀錄（哪張卡、何時開始與結束）；快照當下正在跑與還在排隊的工作 |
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
