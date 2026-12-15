# S4｜X-VLA（xvla，課程專題，機器 A）

> 2026-12-15 寫。訓練與原本的評估由 S 佇列完成（`s4_queue.sh`，2026-12-15 10:01 評完）；第 0 幀修正後的重評由另一個 Claude Code 視窗做（`s5_eval_queue_xvla.sh`，2026-12-15 14:11–17:59；細節在 `S5_frame0_fix.md` 第 12 節）。

## 做法

### 設定

- 從 `lerobot/xvla-base`（0.9B）微調，旗標照 CLAUDE.md §5 的官方建議：
  `--policy.dtype=bfloat16 --policy.action_mode=auto --policy.freeze_vision_encoder=false --policy.freeze_language_encoder=false --policy.train_policy_transformer=true --policy.train_soft_prompts=true`。
- batch size 8、18,000 步（步數的算法見下面），學習率用預設的 1e-4。完整指令在各設定的 `train_cmd.txt` 與 `S_configs.csv`。
- 資料、10 個任務、splits 和 R 相同。N=10、25、50 × 訓練 seed 1000、1001、1002，共 9 個設定，model 欄 `xvla`。
- **`chunk_size`、`n_action_steps` 實際是 30，不是 CLAUDE.md §5 寫的 32。**
  - LeRobot 的預設值是 32；xvla-base 的 config.json 寫 30，用 `--policy.path` 載入時以 config.json 為準。
  - 9 個設定都是 30，彼此可以比。`num_denoising_steps` 是預設的 10。

  ```python
  # /home/user/vla-work/miniforge3/envs/lerobot-mw/lib/python3.12/site-packages/lerobot/policies/xvla/configuration_xvla.py 第 91–92 行
      chunk_size: int = 32
      n_action_steps: int = 32
  ```

  `course_ml/outputs/xvla_base_mw/config.json`（從 xvla-base 原樣複製）第 36–37 行是 `"chunk_size": 30`、`"n_action_steps": 30`；訓練出來的 checkpoint 的 config.json 也是 30。

### 輸入清單：照 K5 對 SmolVLA 的做法

- xvla-base 的 config.json 列了 3 台相機（`image`、`image2`、`image3`）與 8 維 state；Meta-World 只有 1 台相機與 4 維 state。
- 命令列的 `--policy.input_features` 只會合併、刪不掉多的相機，lerobot-eval 比對模擬器時會停下來。
- `make_xvla_base_mw.py` 複製一份 xvla-base 到 `course_ml/outputs/xvla_base_mw`：
  - 權重原封不動。
  - 只把 config.json 的 `input_features` 改成 `observation.images.image`（3×480×480）與 `observation.state`（4 維）。
- 訓練用 `--policy.path=course_ml/outputs/xvla_base_mw`；資料集的相機 key 用 `--rename_map={"observation.image": "observation.images.image"}` 對上。
- 少的兩個視角，LeRobot 會補上全 0 影像並把 mask 設成 False（`num_image_views=3` 不變）：

  ```python
  # /home/user/vla-work/miniforge3/envs/lerobot-mw/lib/python3.12/site-packages/lerobot/policies/xvla/modeling_xvla.py 第 371–379 行（_prepare_images）
          total_views = self.config.num_image_views or stacked_imgs.size(1)
          total_views = max(total_views, stacked_imgs.size(1))
          num_pad = total_views - stacked_imgs.size(1)
          if num_pad > 0:
              pad_shape = (stacked_imgs.size(0), num_pad, *stacked_imgs.shape[2:])
              pad_imgs = stacked_imgs.new_zeros(pad_shape)
              pad_masks = stacked_masks.new_zeros((stacked_masks.size(0), num_pad))
              stacked_imgs = torch.cat([stacked_imgs, pad_imgs], dim=1)
              stacked_masks = torch.cat([stacked_masks, pad_masks], dim=1)
  ```

- state 補零到 `max_state_dim=20`。`action_mode=auto` 時模型輸出 20 維，loss 只算資料集實際的 4 維（CLAUDE.md §5）。

### 步數：訓練時間對齊 R 的 SmolVLA

- 先用 N=50、seed 1000 跑 2,000 步量測（`outputs/s/xvla_2000`；開始前 nvidia-smi 是 828 MiB）：
  - steps/s 4.455。
  - max_memory_reserved 10.34 GiB，低於 24 GB 的停止門檻。
  - nvidia-smi 峰值 11904 MiB。
  - loss@100 0.727 → @2000 0.101。
- 照 R2 的規則，訓練時間對齊 R 的 SmolVLA 20,000 步：
  - SmolVLA 的時間：20,000 ÷ 4.82 steps/s = 4,149 秒。
  - X-VLA 的步數：4,149 × 4.455 = 18,485 步，取整到千位，得 **18,000 步**（`xvla_steps.py`）。
- **所以 X-VLA 看過的樣本比 SmolVLA 少。** X-VLA 是 18,000 步 × 8 = 144,000 個樣本，R 的 SmolVLA 是 20,000 × 16 = 320,000 個，X-VLA 只有 45%。這是「訓練時間對齊」的結果，比較兩個模型時要記得。

### 評估

- 評估方式和 R 相同：10 個任務 × 20 集、`--seed=1000`、`--eval.batch_size=5`，另加 `--rename_map`。
- **bfloat16 的動作轉不成 numpy。**
  - 2026-12-14 15:29 用 2,000 步的 checkpoint 檢查評估，兩次都停在同一行。
  - 證據是 `outputs/s/xvla_2000/eval_bf16_fail2.log` 第 220–223 行：

  ```text
    File "/home/user/vla-work/miniforge3/envs/lerobot-mw/lib/python3.12/site-packages/lerobot/scripts/lerobot_eval.py", line 337, in rollout
      action_numpy: np.ndarray = action.to("cpu").numpy()
                                 ^^^^^^^^^^^^^^^^^^^^^^^^
  TypeError: Got unsupported ScalarType BFloat16
  ```

  - 原因：numpy 沒有 bfloat16 型別，X-VLA 照官方設定用 bfloat16 時，lerobot-eval 就跑不下去。
  - 處理：停下來回報，使用者決定改用 `course_ml/train_vla/xvla_eval_fp32.py`。它照原樣跑 lerobot-eval，只把 `select_action` 輸出的動作轉成 float32；模型仍用 bfloat16 計算，而 bfloat16 轉 float32 不會失真。
- 第一個設定（N=50、seed 1000）成功率 50.0%（100/200），高於 10% 的停止門檻，所以繼續跑完 9 個設定（2026-12-15 10:01）。
- **第 0 幀修正後的重評。**
  - 原本的評估有第 0 幀錯誤（`S5_frame0_fix.md`）。
  - 使用者 2026-12-15 同意用修正版重評 X-VLA 的 9 個 checkpoint，由另一個視窗執行。
  - 用的程式是 `s5_eval_frame0_fixed_xvla.py`：第 0 幀修正（`s5_eval_frame0_fixed.py`）加上同樣的 float32 轉換，旗標照抄原本的評估指令。
- 原始評估檔：
  - 修正前在 `eval_raw_s4/`，從 `outputs/s/xvla_*/eval/eval_info.json` 複製。
  - 修正後在 `eval_raw_s5/xvla_f0fix_*.json`。
- 表格由 `course_ml/train_vla/s4_tables.py` 產生。

## 結果

### 重點

- **修正後 X-VLA 的成功率不隨 N 變化。** N=10 55.7%（334/600）、N=25 54.8%（329/600）、N=50 56.7%（340/600）。N=10 → 50 是 +1.0 個百分點，95% 區間 ±5.6，3 個 seed 不分開。
- **修正前看起來「示範越多越差」，修正後不成立。**
  - 修正前是 54.2 → 51.5 → 49.2%，N=10 → 50 −5.0，3 個 seed 完全分開。
  - 差別在受第 0 幀影響的 5 個任務：成功數（/300，N=10／25／50）修正前 156／139／128，修正後 165／148／166。不受影響的 5 個任務修正前後差不多（169 → 169、170 → 181、167 → 174）。
- **第 0 幀修正對 X-VLA 的效果小。** 受影響任務的淨增加，N=10、25 都是 +9 集／300，落在同一個 checkpoint 重評一次的變動範圍（−9 到 +11）內；只有 N=50 的 +38 看得出效果。ACT 是 +53／+111／+143，SmolVLA 是 +34／+41／+59（`S5_frame0_fix.md` 第 12.5 節）。
- **和另外兩個模型比（修正後，每格 600 集）：**
  - N=10 三個模型幾乎一樣：ACT 56.3%、SmolVLA 55.0%、X-VLA 55.7%。
  - N=25、50 ACT 最高：76.5%、82.0%。
  - X-VLA 和 SmolVLA 分不出：N=25 是 54.8% 對 58.0%（差 3.2），N=50 是 56.7% 對 60.7%（差 4.0），都在 ±5.6 以內。N=50 的 3 個 seed 完全分開（p = 0.10）。
- **訓練正常。** 9 個設定都跑完 18,000 步，沒有 NaN。loss@100 0.84–0.94，最後 0.016–0.031。max_memory_reserved 10.37–10.46 GiB，nvidia-smi 峰值最高 13611 MiB，都低於 24 GB，沒有 WSL 溢出。

### 表 1｜X-VLA 整體成功率（每個 seed 200 集，受影響、不受影響各 100 集；合計是 3 個 seed 共 600 集）

| N | 訓練 seed | 修正前 | 修正後 | 後 − 前（百分點） | 受影響 5 任務：前 → 後 | 不受影響 5 任務：前 → 後 |
|---|---|---|---|---|---|---|
| 10 | 1000 | 53.0%（106/200） | 60.5%（121/200） | +7.5 | 48 → 58 | 58 → 63 |
| 10 | 1001 | 54.0%（108/200） | 51.0%（102/200） | -3.0 | 54 → 51 | 54 → 51 |
| 10 | 1002 | 55.5%（111/200） | 55.5%（111/200） | +0.0 | 54 → 56 | 57 → 55 |
| 10 | 合計 | 54.2%（325/600） | 55.7%（334/600） | +1.5 | 156 → 165 | 169 → 169 |
| 25 | 1000 | 47.0%（94/200） | 55.0%（110/200） | +8.0 | 38 → 46 | 56 → 64 |
| 25 | 1001 | 58.0%（116/200） | 58.0%（116/200） | +0.0 | 53 → 55 | 63 → 61 |
| 25 | 1002 | 49.5%（99/200） | 51.5%（103/200） | +2.0 | 48 → 47 | 51 → 56 |
| 25 | 合計 | 51.5%（309/600） | 54.8%（329/600） | +3.3 | 139 → 148 | 170 → 181 |
| 50 | 1000 | 50.0%（100/200） | 56.5%（113/200） | +6.5 | 43 → 59 | 57 → 54 |
| 50 | 1001 | 50.5%（101/200） | 57.0%（114/200） | +6.5 | 45 → 56 | 56 → 58 |
| 50 | 1002 | 47.0%（94/200） | 56.5%（113/200） | +9.5 | 40 → 51 | 54 → 62 |
| 50 | 合計 | 49.2%（295/600） | 56.7%（340/600） | +7.5 | 128 → 166 | 167 → 174 |

### 表 2｜X-VLA 各任務（3 個 seed 合計的成功集數，每格 60 集；前 → 後；＊ 是受第 0 幀影響的任務）

| 任務 | N=10 | N=25 | N=50 |
|---|---|---|---|
| reach-v3 ＊ | 18 → 24 | 13 → 29 | 6 → 25 |
| button-press-v3 | 60 → 60 | 60 → 60 | 60 → 60 |
| drawer-open-v3 ＊ | 46 → 60 | 49 → 60 | 43 → 60 |
| door-open-v3 | 50 → 47 | 48 → 50 | 52 → 52 |
| bin-picking-v3 | 27 → 27 | 35 → 37 | 31 → 31 |
| hammer-v3 | 16 → 23 | 18 → 24 | 21 → 23 |
| box-close-v3 ＊ | 30 → 28 | 24 → 18 | 16 → 15 |
| pick-place-v3 ＊ | 32 → 26 | 27 → 25 | 30 → 35 |
| assembly-v3 ＊ | 30 → 27 | 26 → 16 | 33 → 31 |
| shelf-place-v3 | 16 → 12 | 9 → 10 | 3 → 8 |

### 表 3｜X-VLA 訓練數字（S_configs.csv；和另一個視窗的評估同時跑，時間只記錄、不和 R 比）

「評估」是原本（第 0 幀修正前）的評估。

| 設定 | 步數 | batch | steps/s | 訓練（h:mm） | 評估（h:mm） | max_memory_reserved (GiB) | max_memory_allocated (GiB) | nvidia-smi 峰值／開始前 (MiB) | loss@100 → 最後 |
|---|---|---|---|---|---|---|---|---|---|
| xvla_n50_s1000 | 18000 | 8 | 3.539 | 1:25 | 0:26 | 10.42 | 9.38 | 13526／1789 | 0.888 → 0.03 |
| xvla_n10_s1000 | 18000 | 8 | 3.473 | 1:27 | 0:26 | 10.46 | 9.38 | 13611／2373 | 0.874 → 0.018 |
| xvla_n25_s1000 | 18000 | 8 | 4.287 | 1:11 | 0:18 | 10.39 | 9.38 | 13208／2136 | 0.933 → 0.027 |
| xvla_n50_s1001 | 18000 | 8 | 4.404 | 1:08 | 0:17 | 10.42 | 9.38 | 11824／695 | 0.932 → 0.028 |
| xvla_n10_s1001 | 18000 | 8 | 4.412 | 1:08 | 0:17 | 10.46 | 9.38 | 11883／670 | 0.84 → 0.016 |
| xvla_n25_s1001 | 18000 | 8 | 4.429 | 1:08 | 0:16 | 10.39 | 9.38 | 11800／670 | 0.916 → 0.025 |
| xvla_n50_s1002 | 18000 | 8 | 4.387 | 1:08 | 0:17 | 10.37 | 9.38 | 11774／670 | 0.941 → 0.031 |
| xvla_n10_s1002 | 18000 | 8 | 4.432 | 1:08 | 0:16 | 10.46 | 9.38 | 11874／670 | 0.881 → 0.017 |
| xvla_n25_s1002 | 18000 | 8 | 4.436 | 1:08 | 0:18 | 10.39 | 9.38 | 11800／670 | 0.939 → 0.028 |

三個模型的比較（修正前後、隨 N 的變化）在 `S_summary.md` 第 3 題。

## 觀察

1. **修正前「N=10 X-VLA 最好」與「X-VLA 隨 N 下降」都來自第 0 幀錯誤。**
   - 修正前 N=10 的 X-VLA 54.2% 比 ACT 47.3%、SmolVLA 49.2% 高；修正後三個模型都在 55.0–56.3%。
   - 修正前 N=50 的受影響任務只有 128/300，是三個 N 裡最低；修正後 166，和 N=10 的 165 一樣。
   - ❌ 為什麼 X-VLA 在 N=50 受第 0 幀的影響比 N=10、25 大，沒有查。
2. **修正後變好的是 drawer-open 和 reach。**
   - drawer-open：9 個 checkpoint 修正後都 20/20（表 2 每格 60/60）。
   - reach：3 個 N 加總從 37 變 78（/180），但每格仍只有 24–29/60。
   - box-close、pick-place、assembly 沒有變好，3 個 N 加總是 70 → 61、89 → 86、89 → 74。這些變化在重評雜訊內：不受影響的 hammer 環境完全沒變，也從 55 變成 70。所以 X-VLA 在這 3 個任務的失敗，大多不是第 0 幀造成的。
3. **X-VLA 推論有隨機性，同一個 checkpoint 重評一次，成功率會變。**
   - 每產生一段動作，都從新抽的高斯雜訊開始去噪：

     ```python
     # /home/user/vla-work/miniforge3/envs/lerobot-mw/lib/python3.12/site-packages/lerobot/policies/xvla/modeling_xvla.py 第 253–256 行（generate_actions）
             if noise is None:
                 noise = torch.randn(
                     batch_size, self.chunk_size, action_dim, device=proprio.device, dtype=target_dtype
                 )
     ```

   - 不受影響的 5 個任務環境沒變，每個 N 的 300 集裡仍有 58／59／63 集換了成敗（S5 第 12.5 節），和 SmolVLA（51／65／55）同一量級；ACT 只有 3／2／3 集。
   - 所以單一 checkpoint 幾個百分點的變化，不能解讀成變好或變差，例如 `xvla_n10_s1001` 修正後 −3.0。
4. **seed 1000 的 3 個設定訓練比較慢。** steps/s 3.47–4.29，其他 6 個是 4.39–4.44。這 3 個設定開始前 nvidia-smi 已有 1789–2373 MiB（其他 6 個約 670–695），當時另一個視窗的評估同時在跑。照 S 階段的規定，時間只記錄，不和 R 比。

## 不確定的地方

1. **X-VLA 看過的樣本只有 SmolVLA 的 45%**（144,000 對 320,000），因為步數是照訓練時間對齊的。X-VLA 的曲線平，和樣本少有沒有關係，❌ 沒有驗證。
2. **每段執行的動作數不同**：X-VLA 30（見「設定」），SmolVLA 50，ACT 100。🔶 S5 第 12.7 節推測這是 X-VLA 受第 0 幀影響比較小的原因，❌ 沒有用同一個模型改 `n_action_steps` 驗證。
3. **精度不同。** X-VLA 照官方設定用 bfloat16，checkpoint 的 config.json 是 `"dtype": "bfloat16"`。R 的 SmolVLA、ACT 是 `"dtype": null`、`"use_amp": false`，SmolVLA 內部各部分實際用什麼精度計算沒有查。精度對成功率的影響 ❌ 沒有驗證。
4. **少了兩個相機視角。** xvla-base 的設定有 3 台相機，這裡只有 1 台，另外兩個補 0 並遮掉（見「輸入清單」）。對成功率的影響 ❌ 沒有量。
5. **只有 3 個訓練 seed，每個 checkpoint 只評一次。** 95% 區間假設 600 集互相獨立，限制同 `S2_noexpert.md`「不確定的地方」第 1 點。重評雜訊是用不受影響的任務估的，S5 第 5 節的限制同樣適用。
