# S5｜修正第 0 幀之後，用 R 的原設定重新評估

- 日期：2026-12-14
- 機器：A（`DAL-WorkStation-9950X`，WSL2 Ubuntu 24.04，RTX 4090）
- 執行者：成員 A
- 環境：conda `lerobot-mw`（LeRobot 0.7.0、Meta-World 3.0.0、mujoco 3.3.0）
- 標記：✅ 已查證／🔶 推論／❌ 待確認

## 重點

- **ACT：只修正第 0 幀、其他設定和 R 完全相同，成功率從 58.7% 升到 82.0%（+23.3 百分點）**，比 S1 縮短每段步數的 78.3% 還高。受第 0 幀影響的 5 個任務從 100 升到 243/300，不受影響的 5 個任務 252 → 249/300，幾乎不變。逐集配對：受影響的組 150 集失敗變成功、7 集成功變失敗；不受影響的組 0 與 3。
- **SmolVLA：51.3% → 60.7%（+9.3 百分點）**，比 S1 的 66.7% 低。受影響的組 123 → 182/300（+59），不受影響的組 185 → 182/300（−3）。
- **所以第 0 幀錯誤確實是 R 階段受影響任務成功率低的主因**，ACT 尤其明顯。S1 的進步有一部分來自「更常重新看畫面」本身：ACT 在不受影響的任務上，S1 救回 R 失敗的 19 集，S5 救回 0 集；SmolVLA 的 hammer 在 S1 是 33/60，在 S5 只有 12/60（R 是 13）。
- **drawer-open：兩個模型都 60/60。** R 階段 18 個設定都沒成功的 7 個位置，兩個模型各 21/21。
- **reach：兩個模型都升到 39/60**（ACT 原本 7，SmolVLA 原本 13）。R 階段從未成功的 9 個位置，ACT 成功 15/27 次、SmolVLA 14/27 次。**S1 報告寫的「reach 失敗的主因大概不是第 0 幀」是錯的**：主因是第 0 幀，只是縮短每段步數救不回來（見第 9 節）。已在 S1 報告加註。
- **SmolVLA 每次重新評估本身就會有不小的變動。** SmolVLA 每次推論都抽一組隨機雜訊，評估前段的結果一變，後面所有任務抽到的雜訊就跟著變。S5 中 SmolVLA 不受影響的 5 個任務環境完全沒變，300 集裡仍有 55 集的成敗和 R 不同（ACT 只有 3 集）。比較 SmolVLA 的兩次評估時，每個任務 60 集裡差 6 集以內不能當成真的差異（見第 5 節）。

## 1. 做了什麼

**問題**（S0 第 4 節）：Meta-World 的 `reset` 會把物體與目標位置設兩次，第二次設完沒有重新計算位置，所以第 0 幀的畫面和狀態顯示的是第一次的位置，走了第 1 步才跳到真正的位置。`/home/user/vla-work/miniforge3/envs/lerobot-mw/lib/python3.12/site-packages/metaworld/sawyer_xyz_env.py`：

```python
676         self.curr_path_length = 0
677         self.reset_model()
678         obs, info = super().reset()
679         self._prev_obs = obs[:18].copy()
680         obs[18:36] = self._prev_obs
```

第 677 行先設一次位置；第 678 行的 `super().reset()`（gymnasium 的 MuJoCo 環境）會清空模擬狀態，再呼叫一次 `reset_model()` 重抽位置。第二次只改了模型裡物體的設定位置，沒有呼叫 `mujoco.mj_forward` 重新計算，所以畫面與觀測拿到的還是舊的位置。訓練示範沒有這個問題（S0 第 4 節）。

**修正**：在 LeRobot 的 `MetaworldEnv.reset` 之後補一次 `mujoco.mj_forward`（只重新計算位置、速度等衍生量，不推進模擬時間），再重新產生第 0 幀的觀測。不改 LeRobot 與 Meta-World 套件的原始碼，而是另寫一支評估程式 `course_ml/train_vla/s5_eval_frame0_fixed.py`，在程式裡替換 `MetaworldEnv.reset`，再呼叫 `lerobot-eval` 原本的 `main()`。

被替換的原函式，`/home/user/vla-work/miniforge3/envs/lerobot-mw/lib/python3.12/site-packages/lerobot/sim/integrations/metaworld.py`：

```python
223         self._ensure_env()
224         super().reset(seed=seed)
225
226         if seed is not None:
227             self._env.seed(seed)
228         raw_obs, info = self._env.reset(seed=seed)
229
230         observation = self._format_raw_obs(raw_obs)
```

替換後的流程（`s5_eval_frame0_fixed.py`）：先呼叫原本的 `reset`（環境的隨機數用法和 R 完全相同，所以第 k 集的位置不變），再 `mj_forward`，再照 `sawyer_xyz_env.py:679-680` 的做法重建觀測（目前狀態、上一步狀態、目標位置），最後用 LeRobot 原本的 `_format_raw_obs` 重新產生畫面與 `agent_pos`。

**為什麼替換要寫在程式最外層**：LeRobot 評估時，每個環境在獨立的子行程裡跑（`lerobot/sim/local_vector_env.py:148`，`multiprocessing.get_context("forkserver")`）。forkserver 建立子行程時會重新載入主程式的最外層，但不會執行 `if __name__ == "__main__":` 裡面的內容。所以替換寫在最外層、呼叫 `main()` 寫在 `if __name__ == "__main__":` 裡，子行程才會用到修正版。每個子行程第一次 reset 時會印一行 `[s5] frame-0 fix active in pid ...`，用來確認修正有生效。

**評估設定**：和 R 完全相同，只把 `lerobot-eval` 換成上面的程式。checkpoint 是 R 階段 N=50 的 6 個（和 S1 同一批），不加 `--policy.n_action_steps`（ACT 100、SmolVLA 50）。完整指令（`course_ml/outputs/s5/<設定>/eval_cmd.txt`，以 SmolVLA seed 1000 為例；ACT 沒有 `--rename_map`）：

```
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python course_ml/train_vla/s5_eval_frame0_fixed.py \
  --policy.path=course_ml/outputs/r/smolvla_n50_s1000/train/checkpoints/last/pretrained_model \
  '--rename_map={"observation.image": "observation.images.camera1"}' \
  --env.type=metaworld \
  --env.task=reach-v3,button-press-v3,drawer-open-v3,door-open-v3,bin-picking-v3,hammer-v3,box-close-v3,pick-place-v3,assembly-v3,shelf-place-v3 \
  --eval.n_episodes=20 --eval.batch_size=5 --seed=1000 --policy.device=cuda \
  --output_dir=course_ml/outputs/s5/smolvla_f0fix_n50_s1000/eval
```

在 `S5_runs.csv` 中，`model` 欄填 `act_f0fix`、`smolvla_f0fix`，`note` 欄填 `frame0_fixed`。

## 2. 修正有沒有生效 ✅

**檢查 1：修正前後的環境比較**（`course_ml/train_vla/s5_check_frame0.py` → `S5_frame0_check.csv`；10 個任務 × 20 個 reset seed，和評估用的 seed 999+k 相同）

| 任務 | 修正前第 0 幀偏移 (m) | 修正後 | 第 0 幀畫面平均像素差 | 走 30 步後狀態最大差 | 走 30 步後畫面差 |
|---|---|---|---|---|---|
| reach | 0.043–0.238 | 0 | 0.11–0.27 | 7.2e-08 | 0 |
| drawer-open | 0.002–0.177 | 0 | 0.16–2.25 | 6.7e-15 | 0 |
| box-close | 0.009–0.187 | 0 | 0.05–0.17 | 7.5e-14 | 0 |
| pick-place | 0.043–0.238 | 0 | 0.14–0.27 | 7.2e-08 | 0 |
| assembly | 0.056–0.291 | 0 | 0.04–0.18 | 1.0e-14 | 0 |
| 其他 5 個任務 | 0 | 0 | 0 | ≤ 8.3e-14 | 0 |

- 「偏移」= 第 0 幀觀測裡的物體／目標位置和第 1 步之後真正位置的距離。修正後 10 個任務全部是 0。
- 關節角度（`qpos`）修正前後完全相同；`agent_pos` 只有 drawer-open 差 7.7e-05，其他 0。drawer-open 修正後，第 0 幀的把手 x 和目標 x 相等（差 0.0），和訓練示範一樣（S0 第 4 節）。
- 前 3 個 seed 用同一串隨機動作走 30 步，修正前後的畫面完全相同，狀態最多差 7.2e-08 m。所以修正只改了第 0 幀，沒有改變之後的物理。不受影響的 5 個任務第 0 幀也完全相同。

**檢查 2：小規模試跑**（ACT seed 1000，drawer-open 與 reach 各 5 集，`course_ml/outputs/s5/smoke_act_n50_s1000/`）：exit 0；log 有 10 行 `[s5] frame-0 fix active`（5 個子行程 × 2 個任務）。把影片第 1 幀和「修正版／舊版」第 0 幀重建畫面比較，S5 影片 10 支都比較接近修正版，R 的影片比較接近舊版；第 1 → 2 幀的畫面跳動 S5 是 0.38–0.51，R 是 0.56–1.88。

**檢查 3：正式評估**：6 個評估都 `exit=0`，每個的 `eval.log` 都有 50 行 `[s5] frame-0 fix active`（5 個子行程 × 10 個任務）。佇列在少於 50 行時會停下來，沒有發生。

## 3. 整體成功率

| 模型 | 訓練 seed | R（原設定） | S1（縮短每段步數） | S5（原設定 + 修正第 0 幀） | S5 − R | S5 − S1 |
|---|---|---|---|---|---|---|
| act | 1000 | 57.5%（115/200） | 74.5%（149/200） | 80.5%（161/200） | +23.0 | +6.0 |
| act | 1001 | 61.0%（122/200） | 84.0%（168/200） | 84.0%（168/200） | +23.0 | +0.0 |
| act | 1002 | 57.5%（115/200） | 76.5%（153/200） | 81.5%（163/200） | +24.0 | +5.0 |
| act | 合計 | 58.7%（352/600） | 78.3%（470/600） | 82.0%（492/600） | +23.3 | +3.7 |
| smolvla | 1000 | 51.0%（102/200） | 63.0%（126/200） | 59.5%（119/200） | +8.5 | −3.5 |
| smolvla | 1001 | 51.0%（102/200） | 68.5%（137/200） | 60.5%（121/200） | +9.5 | −8.0 |
| smolvla | 1002 | 52.0%（104/200） | 68.5%（137/200） | 62.0%（124/200） | +10.0 | −6.5 |
| smolvla | 合計 | 51.3%（308/600） | 66.7%（400/600） | 60.7%（364/600） | +9.3 | −6.0 |

S1 的 `n_action_steps`：ACT 25、SmolVLA 10。3 個 seed 的方向都一致：S5 都比 R 高；ACT 的 S5 ≥ S1，SmolVLA 的 S5 < S1。

## 4. 逐任務（3 個 seed 加總，每格 60 集）

| 任務 | 第 0 幀偏移 | act R | act S1 | act S5 | smolvla R | smolvla S1 | smolvla S5 |
|---|---|---|---|---|---|---|---|
| reach-v3 | 有 | 7 | 9 | **39** | 13 | 24 | **39** |
| button-press-v3 | 無 | 60 | 60 | 60 | 60 | 60 | 60 |
| drawer-open-v3 | 有 | 35 | 59 | **60** | 33 | 49 | **60** |
| door-open-v3 | 無 | 51 | 55 | 50 | 52 | 55 | 55 |
| bin-picking-v3 | 無 | 55 | 57 | 53 | 46 | 36 | 40 |
| hammer-v3 | 無 | 51 | 50 | 51 | 13 | 33 | 12 |
| box-close-v3 | 有 | 27 | 38 | 39 | 24 | 43 | 18 |
| pick-place-v3 | 有 | 22 | 46 | 50 | 30 | 50 | 46 |
| assembly-v3 | 有 | 9 | 53 | **55** | 23 | 27 | 19 |
| shelf-place-v3 | 無 | 35 | 43 | 35 | 14 | 23 | 15 |
| **受影響的 5 個任務（/300）** | | **100** | **205** | **243** | **123** | **193** | **182** |
| **不受影響的 5 個任務（/300）** | | **252** | **265** | **249** | **185** | **207** | **182** |

- ACT：受影響的 5 個任務全部升高，assembly 9 → 55、reach 7 → 39、drawer-open 35 → 60、pick-place 22 → 50、box-close 27 → 39。不受影響的 5 個任務和 R 相差都在 2 集以內（door −1、bin −2、hammer 0、shelf 0）。
- SmolVLA：reach 13 → 39、drawer-open 33 → 60、pick-place 30 → 46 明顯升高；box-close（24 → 18）、assembly（23 → 19）沒有升高。這兩個差異的大小和 SmolVLA 不受影響任務的變動（bin-picking 46 → 40）差不多，所以只能說「沒有改善」，不能說「變差」（見第 5 節）。
- SmolVLA 在 S1 進步、在 S5 沒進步的任務：hammer（13 → 33 對 12）、box-close（24 → 43 對 18）、shelf-place（14 → 23 對 15）。hammer 與 shelf-place 不受第 0 幀影響，所以 S1 在這幾個任務的進步來自更常重新推論。hammer 在 S1 的 3 個 seed 分別是 10、11、12（R 是 4、4、5），方向一致，大於第 5 節的雜訊。

## 5. 逐集配對與 SmolVLA 的重評雜訊

同一個 checkpoint、同一個評估位置（第 k 集的 reset seed 都是 999+k），R 和 S5 各評一次：

| 模型 | 任務範圍 | 失敗 → 成功 | 成功 → 失敗 | 兩次都成功 | 兩次都失敗 | 成敗不同的集數 |
|---|---|---|---|---|---|---|
| act | 受影響的 5 個 | 150 | 7 | 93 | 50 | 157 |
| act | 不受影響的 5 個 | 0 | 3 | 249 | 48 | 3 |
| smolvla | 受影響的 5 個 | 87 | 28 | 95 | 90 | 115 |
| smolvla | 不受影響的 5 個 | 26 | 29 | 156 | 89 | 55 |

不受影響的 5 個任務在 S5 和 R 之間，環境完全相同（第 2 節：第 0 幀與之後 30 步的畫面都一樣），模型也相同。所以這一組的「成敗不同」就是「同一個設定重評一次會變多少」：

- **ACT：3/300 集。** ACT 推論時沒有隨機性：只有訓練時才從 VAE 抽樣，推論時潛在向量固定為 0（`lerobot/policies/act/modeling_act.py`）：

  ```python
  408         if self.config.use_vae and self.training:
  ...
  465             latent_sample = torch.zeros([batch_size, self.config.latent_dim], dtype=torch.float32).to(
  ```

  剩下的 3 集（seed 1000 bin-picking 2 集、seed 1002 door-open 1 集）🔶 可能來自修正後物理狀態約 1e-14 的浮點差異在 500 步的接觸中被放大，或 GPU 計算的非確定性。沒有查證。

- **SmolVLA：55/300 集（18%），淨變化 −3。** SmolVLA 每產生一段動作，都從新抽的高斯雜訊開始去噪：

  `lerobot/policies/smolvla/modeling_smolvla.py`：
  ```python
  790         if noise is None:
  791             actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
  792             noise = self.sample_noise(actions_shape, device)
  ```
  `lerobot/policies/common/flow_matching.py`：
  ```python
  154     if distribution == "normal":
  155         return torch.normal(
  ```

  `torch.normal` 用的是 PyTorch 全域的隨機數。整個評估只在開頭設一次 seed（`lerobot/scripts/lerobot_eval.py:833`，`set_seed(cfg.seed)`），10 個任務在同一個行程裡依序執行（`lerobot_eval.py:1168-1178`；`max_parallel_tasks` 預設 1，`lerobot/envs/configs.py:77`）。而成功的集會提早結束（`lerobot/sim/integrations/metaworld.py:257-258`）：

  ```python
  257         is_success = bool(info.get("success", 0))
  258         terminated = done or is_success
  ```

  所以第一個任務 reach 的成敗一改變，推論次數就改變，之後每個任務抽到的雜訊都和 R 不同。不受影響的任務雖然環境相同，抽到的雜訊不同，結果就不同。✅ 程式碼的路徑已查證；🔶「55 集的差異全部來自這個原因」沒有另外驗證。

**這代表什麼**：
- ACT 的比較幾乎沒有雜訊：受影響的組 150 對 7 是很明確的差異。
- SmolVLA 每次評估本身大約有 18% 的集會換成敗，各任務 60 集的總數在這一組中最多差 6 集（bin-picking 46 → 40）。受影響的組淨增加 +59（87 − 28），遠大於不受影響的組的 −3，所以「修正第 0 幀讓 SmolVLA 變好」成立；但個別任務差 6 集以內的變化（box-close −6、assembly −4）不能解讀。
- 這也影響 S1 的解讀：S1 中 SmolVLA 有 45 集成功變失敗、bin-picking 46 → 36，有一部分可能就是這個雜訊（S5 的 bin-picking 也從 46 變成 40，而 S5 沒有改 bin-picking 的任何東西）。

## 6. S1 和 S5 救回的是不是同一批集

R 失敗的集，在 S1 與 S5 各有沒有成功：

| 模型 | 任務範圍 | R 失敗的集數 | 只有 S1 成功 | 只有 S5 成功 | S1、S5 都成功 | S1、S5 都失敗 |
|---|---|---|---|---|---|---|
| act | 受影響的 5 個 | 200 | 10 | 50 | 100 | 40 |
| act | 不受影響的 5 個 | 48 | 19 | 0 | 0 | 29 |
| smolvla | 受影響的 5 個 | 177 | 39 | 36 | 51 | 51 |
| smolvla | 不受影響的 5 個 | 115 | 30 | 9 | 17 | 59 |

- ACT 受影響的組：S1 救回的 110 集中，100 集 S5 也救回；S5 另外多救回 50 集，其中 30 集是 reach。所以 ACT 在受影響任務上，S1 的效果幾乎都包含在 S5 裡。
- ACT 不受影響的組：S1 救回 19 集，S5 一集都沒有。這 19 集是「更常重新推論」本身的效果。
- SmolVLA 兩種改法救回的集重疊較少（只有 S1 39、只有 S5 36、都有 51），但 SmolVLA 每次重評本身就有約 18% 的集換成敗（第 5 節），所以這個表的 SmolVLA 部分不能當成精確的拆分。
- 🔶 兩種改法的效果可能可以疊加：同時修正第 0 幀並縮短每段步數，ACT 在受影響的任務大概接近 S5、在不受影響的任務接近 S1。沒有測（見第 9 節建議）。

## 7. drawer-open 與 reach 的 20 個位置

每格是 3 個 seed 中成功幾個。粗體 = R 階段 18 個設定（2 個模型 × N=10/25/50 × 3 個 seed）都沒成功的位置。「第 0 幀偏移」= 修正前第 0 幀顯示位置和真正位置的距離（`S0_positions.csv`）。

### drawer-open-v3

| 集 | 第 0 幀偏移 (m) | R 18 個設定 | act R | act S1 | act S5 | smolvla R | smolvla S1 | smolvla S5 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.064 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 2 | 0.049 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 3 | 0.002 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| **4** | 0.095 | 0/18 | 0/3 | 3/3 | 3/3 | 0/3 | 2/3 | 3/3 |
| 5 | 0.076 | 16/18 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| **6** | 0.111 | 0/18 | 0/3 | 3/3 | 3/3 | 0/3 | 1/3 | 3/3 |
| 7 | 0.020 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 8 | 0.025 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| **9** | 0.163 | 0/18 | 0/3 | 3/3 | 3/3 | 0/3 | 2/3 | 3/3 |
| 10 | 0.045 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| **11** | 0.177 | 0/18 | 0/3 | 2/3 | 3/3 | 0/3 | 0/3 | 3/3 |
| 12 | 0.040 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| **13** | 0.111 | 0/18 | 0/3 | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 |
| 14 | 0.069 | 10/18 | 2/3 | 3/3 | 3/3 | 0/3 | 1/3 | 3/3 |
| **15** | 0.111 | 0/18 | 0/3 | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 |
| 16 | 0.053 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 17 | 0.070 | 9/18 | 3/3 | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 |
| 18 | 0.064 | 16/18 | 2/3 | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 |
| 19 | 0.044 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| **20** | 0.122 | 0/18 | 0/3 | 3/3 | 3/3 | 0/3 | 2/3 | 3/3 |

- S5 兩個模型 20 個位置全部 3/3。SmolVLA 在 S1 還救不回的偏移最大的位置（第 11 集 0/3、第 6 集 1/3），S5 都 3/3。
- 所以 drawer-open 的失敗完全來自第 0 幀，不是模型學不會。

### reach-v3

| 集 | 第 0 幀偏移 (m) | R 18 個設定 | act R | act S1 | act S5 | smolvla R | smolvla S1 | smolvla S5 |
|---|---|---|---|---|---|---|---|---|
| **1** | 0.136 | 0/18 | 0/3 | 0/3 | 2/3 | 0/3 | 0/3 | 3/3 |
| **2** | 0.238 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| 3 | 0.079 | 13/18 | 1/3 | 1/3 | 0/3 | 3/3 | 3/3 | 3/3 |
| 4 | 0.155 | 3/18 | 0/3 | 0/3 | 2/3 | 0/3 | 2/3 | 0/3 |
| **5** | 0.179 | 0/18 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 0/3 |
| 6 | 0.210 | 3/18 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 3/3 |
| **7** | 0.120 | 0/18 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 3/3 |
| 8 | 0.110 | 4/18 | 0/3 | 0/3 | 0/3 | 0/3 | 2/3 | 3/3 |
| **9** | 0.217 | 0/18 | 0/3 | 0/3 | 2/3 | 0/3 | 0/3 | 2/3 |
| 10 | 0.141 | 8/18 | 1/3 | 0/3 | 1/3 | 0/3 | 0/3 | 3/3 |
| **11** | 0.095 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 | 2/3 | 0/3 |
| **12** | 0.165 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 |
| 13 | 0.121 | 3/18 | 0/3 | 0/3 | 3/3 | 0/3 | 3/3 | 0/3 |
| 14 | 0.049 | 17/18 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 |
| **15** | 0.106 | 0/18 | 0/3 | 0/3 | 2/3 | 0/3 | 0/3 | 2/3 |
| 16 | 0.052 | 8/18 | 2/3 | 3/3 | 3/3 | 1/3 | 3/3 | 3/3 |
| **17** | 0.122 | 0/18 | 0/3 | 1/3 | 3/3 | 0/3 | 3/3 | 3/3 |
| 18 | 0.223 | 2/18 | 0/3 | 1/3 | 3/3 | 0/3 | 0/3 | 3/3 |
| 19 | 0.043 | 10/18 | 0/3 | 0/3 | 3/3 | 3/3 | 0/3 | 2/3 |
| 20 | 0.099 | 14/18 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 |

- 9 個從未成功的位置：ACT S5 成功 15/27 次（S1 是 1/27），SmolVLA S5 成功 14/27 次（S1 是 5/27）。
- 第 2 集在 6 個設定都是 0/3；第 11 集兩個模型的 S5 都是 0/3（SmolVLA S1 有 2/3）。修正後偏移已經是 0，所以這兩個位置的失敗是別的原因，❌ 沒查。
- reach 在 S5 仍只有 39/60（65%）；ACT 只有 shelf-place（35）比它低，box-close 也是 39。剩下的失敗原因沒查。

## 8. 評估時間與 GPU

| 設定 | 開始 | lerobot-eval 的 eval_s | 牆上時間 | 開始時 GPU 已用 (MiB) / 使用率 | 評估期間 GPU 峰值 (MiB) | nvidia-smi 取樣數 |
|---|---|---|---|---|---|---|
| act_f0fix_n50_s1000 | 00:46:56 | 603 s | 10:11 | 4934 / 67% | 5953 | 1215 |
| smolvla_f0fix_n50_s1000 | 00:57:07 | 1055 s | 17:48 | 4947 / 68% | 6523 | 2128 |
| act_f0fix_n50_s1001 | 01:14:55 | 588 s | 9:58 | 4929 / 92% | 5924 | 1189 |
| smolvla_f0fix_n50_s1001 | 01:24:53 | 997 s | 16:51 | 4933 / 65% | 6503 | 2013 |
| act_f0fix_n50_s1002 | 01:41:44 | 608 s | 10:15 | 4929 / 82% | 6089 | 1224 |
| smolvla_f0fix_n50_s1002 | 01:51:59 | 1220 s | 20:32 | 4929 / 79% | 6499 | 2440 |

- 佇列：00:46:56 開始，02:12:31 結束，6 個都 `exit=0`（`course_ml/outputs/s5/queue.log`）。
- **GPU 和另一個視窗共用。** 另一個視窗的 S 階段佇列在 00:29:27–01:53:06 訓練 `smolvla_noexpert_n50_s1001`（開始時 GPU 已用約 4.9 GB 就是這個訓練），01:53:16 開始評估同一個模型（`course_ml/outputs/s/queue.log`）。所以前 5 個評估都和它的訓練重疊；最後一個 `smolvla_f0fix_n50_s1002` 的前約 1 分鐘和訓練重疊，之後全程和它的評估重疊，比另外 2 個 SmolVLA 慢（1220 s 對 997–1055 s），🔶 大概就是這個原因。
- ACT 約 10 分鐘，比 R（807–857 s）快，因為成功的集提早結束、總步數變少。SmolVLA 前 2 個（997、1055 s）和 R（1014–1044 s）差不多。R 評估時 GPU 只有自己在用（S1 報告第 6 節），所以兩者的時間只能當參考。
- 峰值減開始時：ACT 約多 1.0–1.2 GB，SmolVLA 約多 1.6 GB，和 S1 差不多。🔶 這個相減不精確，因為另一個視窗的用量在評估期間也會變。整張卡最高 6523 MiB，遠低於 24 GB，沒有 WSL 溢出的問題。
- 機器 A 的 WSL 時鐘有時快約 9.3%，上面兩種時間都用 WSL 的時鐘，可能偏大。

## 9. 這代表什麼、不確定的地方

**這代表什麼**

- R 階段 ACT 與 SmolVLA 在受影響的 5 個任務上的成功率，是在評估環境有錯的情況下量的，低估了模型本身的能力。修正後 ACT 從 58.7% 變成 82.0%，SmolVLA 從 51.3% 變成 60.7%。
- 修正前，ACT 明顯比 SmolVLA 低的任務是 reach（7 對 13）、pick-place（22 對 30）、assembly（9 對 23）；修正後 reach 39 對 39、pick-place 50 對 46、assembly 55 對 19。所以 R 階段「哪個模型在哪個任務比較好」的結論，在受影響的任務上要重新看。
- `runs.csv` 裡 R 階段 ACT、SmolVLA 的數字，以及 `02_figures/demo_count_curve.png`（B 的圖）用的 ACT、SmolVLA 數字，都是修正前的。🔶 B 的狀態向量基線（MLP、kNN、Ridge）如果每一步都重新決定動作，第 0 幀錯誤只會影響第 1 步；沒有查 B 用的評估流程。
- 要用 R 還是 S5 的數字當 ACT、SmolVLA 的主要結果，是報告設計的決定，請 A 與組員決定。

**對 S1 報告的更正**

- S1 報告寫「reach 失敗的主因大概不是第 0 幀」——**這是錯的**。S5 修正第 0 幀後，reach 從 ACT 7、SmolVLA 13 升到都是 39/60。S1 縮短每段步數救不回 reach，🔶 可能是因為 reach 的示範很短（中位數 44 步），即使每段 25 步，手在第一段就已經往錯的目標走了一大段；沒有查證。
- S1 報告第 4 節對 SmolVLA「成功 → 失敗 45 集」的推測（每次推論都有隨機雜訊），第 5 節查到的程式碼支持「SmolVLA 的評估有隨機性，而且前面任務的結果會改變後面任務抽到的雜訊」；S1 推測的「推論次數變多讓每段之間的動作比較不連貫」仍然沒有查證。
- 已在 `S1_action_steps.md` 的重點與第 7 節加上指向本檔的更正說明，原文保留。

**不確定的地方**

- ❌ reach 第 2、11 集修正後仍然失敗的原因沒查。
- ❌ SmolVLA 的 box-close、assembly 修正後沒有改善，但 ACT 有大幅改善，原因沒查。S1 中 SmolVLA 的 box-close 有改善（24 → 43），所以 🔶 SmolVLA 在這兩個任務的失敗可能比較多來自長段動作執行時的誤差累積，而不是第 0 幀；沒有查證。
- 每個設定只評一次。SmolVLA 的重評雜訊是用不受影響的 5 個任務估的（300 集裡 55 集換成敗），沒有另外做「同一個設定換一組雜訊重評」的實驗。LeRobot 的命令列沒有可以只改推論雜訊、不改環境位置的 seed 參數（`--seed` 同時決定環境位置），所以要另外寫程式才能做。
- ACT 不受影響的組那 3 集差異的原因沒查（第 5 節）。

**建議的下一步（提議，沒有做，要不要做請 A 與論文 Agent 決定）**

1. **2×2 補完**：修正第 0 幀 + 縮短每段步數（ACT 25、SmolVLA 10），用同一批 6 個 checkpoint 評估。可以看兩個效果能不能疊加（第 6 節）。用 `s5_eval_frame0_fixed.py` 加 `--policy.n_action_steps` 即可，不需要新程式。預計約 1.5–2.5 小時（S1 的 SmolVLA 每個約 28–30 分）。
2. 看 reach 第 2、11 集與 SmolVLA box-close 的失敗影片（S5 的影片在 `course_ml/outputs/s5/<設定>/eval/videos/`），確認手臂往哪裡走。

## 10. 檔案與重現

| 檔案 | 內容 |
|---|---|
| `course_ml/results/S5_runs.csv` | 6 個設定 × 10 個任務 = 60 列，欄位同 `runs.csv` |
| `course_ml/results/eval_raw_s5/<設定>.json` | 6 份 `eval_info.json` 原檔（含逐集成功與否、影片路徑） |
| `course_ml/results/S5_frame0_check.csv` | 第 2 節檢查 1 的逐集表（10 個任務 × 20 個 seed） |
| `course_ml/outputs/s5/<設定>/` | `eval_cmd.txt`、`eval_baseline.txt`、`eval_nvsmi.csv`、`eval_time.txt`、`eval_exit.txt`、`eval.log`、`eval/`（影片）；不進 git。共 610 支影片（含試跑 10 支），104 MB |
| `course_ml/outputs/s5/queue.log` | 佇列紀錄 |
| `course_ml/train_vla/s5_eval_frame0_fixed.py` | 修正第 0 幀的評估程式（不改 LeRobot 套件） |
| `course_ml/train_vla/s5_check_frame0.py` | 第 2 節檢查 1 |
| `course_ml/train_vla/s5_eval_queue.sh` | 評估佇列（tmux `s5_eval`，一次一個評估） |
| `course_ml/train_vla/s1_eval_to_csv.py` | 從 `eval_info.json` 寫結果表（第 6 個參數指定輸出檔，S5 寫 `S5_runs.csv`） |
| `course_ml/train_vla/s5_tables.py` | 印出本檔第 3–8 節的表 |

重新產生本檔的表：

```
cd ~/vla-bringup
source course_ml/env_mw.sh
python course_ml/train_vla/s5_tables.py
```

S5 的影片沒有複製到 Drive 資料夾（`C:\Users\User\Desktop\Hong_Vla\course_ml_drive\`），要不要加請 A 決定。
