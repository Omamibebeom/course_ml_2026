# S2｜動作頭的預訓練有沒有幫助（smolvla_noexpert，課程專題，機器 A）

> 2026-12-13 寫。這一版只有開跑前的設定比對；6 個設定跑完後補上結果表、觀察與不確定的地方。
> 標記：✅ 已查證／🔶 推論／❌ 待確認。

## 做法

- smolvla_noexpert：`--policy.type=smolvla --policy.load_vlm_weights=true`（K 階段報告裡的那條路），只載入視覺語言模型（SmolVLM2）的權重，動作專家與 5 個投影層隨機初始化。
- 對照組：R 階段的 SmolVLA（`--policy.path=course_ml/outputs/smolvla_base_mw`，視覺語言模型與動作頭都來自 `lerobot/smolvla_base`）。
- N=10、50 × 訓練 seed 1000、1001、1002，20,000 步，batch 16，評估同 R（每任務 20 集、`--seed=1000`、`--eval.batch_size=5`）。佇列：`course_ml/train_vla/s_queue.sh`。

## 開跑前的設定比對

方法：用 S2 的指令試跑 20 步（`course_ml/outputs/s/s2_check/`，seed 1000、N=50），再用 `course_ml/train_vla/s2_compare.py` 把它存出的 checkpoint 和 R 的 `smolvla_n50_s1000` 逐項比對：`config.json`（64 項）、`train_config.json`（212 項）、前後處理的 json 與正規化統計、權重。權重另外和 `smolvla_base_mw`（R 的起點）比。

`SmolVLAConfig` 的預設值有 3 項和 `smolvla_base_mw` 的 `config.json` 不同，用旗標改成相同：

| 欄位 | smolvla_base_mw | 預設值 | S2 用的 | 說明 |
|---|---|---|---|---|
| `pad_language_to` | `max_length` | `longest` | `--policy.pad_language_to=max_length` | 任務文字補到 48 個 token；會影響計算，必須對齊 |
| `prefix_length` | 0 | -1 | `--policy.prefix_length=0` | 兩個值行為相同：只在大於 0 時補長度（`modeling_smolvla.py:689`） |
| `num_expert_layers` | 0 | -1 | `--policy.num_expert_layers=0` | 兩個值行為相同：小於等於 0 時動作專家和 VLM 同層數（`smolvlm_with_expert.py:113`） |

加了這 3 個旗標之後的比對結果：

| 項目 | R（smolvla_base_mw 微調） | S2（noexpert） | 相同？ |
|---|---|---|---|
| `chunk_size`／`n_action_steps`／`num_steps` | 50／50／10 | 50／50／10 | ✅ |
| 凍結的部分 | `freeze_vision_encoder`、`train_expert_only`、`train_state_proj` 都是 true | 同左 | ✅ |
| 可訓練參數／總參數 | 99,880,992／450,046,176（R 的 train.log） | 99,880,992／450,046,176（試跑 log） | ✅ |
| 優化器 | AdamW，lr 1e-4，betas (0.9, 0.95)，eps 1e-8，weight decay 1e-10，grad clip 10 | 同左（`train_config.json` 逐項相同） | ✅ |
| 學習率排程 | cosine，warmup 1,000、decay 30,000、最低 2.5e-6；20,000 步時自動縮放成 warmup 666、decay 20,000 | 同左 | ✅ |
| 影像大小 | `resize_imgs_with_padding` 512×512 | 同左 | ✅ |
| 文字前處理 | tokenizer 補到 `max_length` 48、右邊補、會截斷 | 同左（`policy_preprocessor.json` 相同） | ✅ |
| 正規化統計 | 由 500 集算出 | 120 個張量數值完全相同（影像的 10 個只差 key 名，影像本身不做正規化） | ✅ |
| 其餘 `config.json`／`train_config.json` 欄位 | | 除本表列出的項目，逐項相同（資料集、batch、seed、num_workers 等） | ✅ |
| 視覺語言模型的權重（345 個張量，350,165,184 個參數，bf16） | SmolVLM2 前 16 層 | 和 `smolvla_base_mw` 逐一比對，345 個張量完全相同 | ✅ |
| 動作專家＋5 個投影層的初始權重（約 99.9M 個參數） | `smolvla_base` 預訓練的 | 隨機初始化：145＋10 個張量裡 122 個和 `smolvla_base_mw` 不同 | 刻意不同 |
| 相機的 key | `observation.images.camera1`（`--rename_map` 改名） | `observation.image`（資料集原本的名字） | 只差名字 |

- 動作專家有 33 個張量相同：這些都是 RMSNorm 的權重，兩邊都等於 1.0（✅ 逐一檢查過）。🔶 原因推測：參數用 bf16 存，數值 1.0 附近 bf16 的最小間隔約 0.004–0.008，Adam 每步約 1e-4 的更新會被捨入掉，所以預訓練之後仍是 1.0。R 與 S2 都一樣，不影響比較。
- 相機 key 不同的原因：fresh 初始化不接受 `--rename_map`（試跑第一次的錯誤：`` ValueError: `rename_map` requires a pretrained policy checkpoint. ``）。SmolVLA 只有一台相機，key 的名字不進入計算；評估時也不需要 `--rename_map`，做法同 ACT。
- 兩邊每個張量的 dtype 都相同：視覺語言模型全是 bf16，動作專家有 bf16 也有 fp32，5 個投影層是 fp32。原因：`smolvla_base` 的 config 本來就是 `load_vlm_weights=true`，R 也是先用 bf16 載入 SmolVLM2，再用 `smolvla_base` 的權重覆蓋（`smolvlm_with_expert.py:90-96`）。

## 結果

（佇列跑完後補上）
