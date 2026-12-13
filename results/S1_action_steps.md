# S1｜縮短每段執行的動作數（n_action_steps）

- 日期：2026-12-13
- 機器：A（`DAL-WorkStation-9950X`，WSL2 Ubuntu 24.04，RTX 4090）
- 執行者：成員 A
- 環境：conda `lerobot-mw`（LeRobot 0.7.0、Meta-World 3.0.0、mujoco 3.3.0）
- 標記：✅ 已查證／🔶 推論／❌ 待確認

## 重點

- **兩個模型縮短每段動作數之後都變好。** ACT（每段 100 → 25 步）從 58.7% 升到 78.3%（+19.7 百分點）；SmolVLA（50 → 10 步）從 51.3% 升到 66.7%（+15.3 百分點）。3 個 seed 都升高，沒有例外。
- **主要的增加來自受 S0「第 0 幀位置錯誤」影響的 5 個任務。** ACT：受影響的組 100 → 205/300（+105），不受影響的組 252 → 265/300（+13）。SmolVLA：123 → 193（+70），185 → 207（+22）。這兩組原本可以進步的空間不一樣，所以另外用「原本失敗的集有幾成變成功」比較：ACT 受影響的組 55%、不受影響的組 40%；SmolVLA 分別是 51% 與 41%。受影響的組還是比較多。
- **drawer-open：** ACT 縮短後 59/60。R 階段 18 個設定都沒成功過的 7 個位置，ACT 縮短後成功 20/21 次，SmolVLA 縮短後成功 13/21 次。
- **reach 幾乎沒變**（ACT 7 → 9/60）。R 階段從未成功的 9 個位置，有 7 個在兩個縮短設定中仍然 0/3。所以 reach 失敗的主因大概不是第 0 幀，原因還沒查（見第 7 節）。**（2026-12-14 更正：這個推論是錯的。S5 修正第 0 幀、其他設定和 R 相同時，reach 升到兩個模型都 39/60，從未成功的 9 個位置 ACT 成功 15/27 次；主因是第 0 幀，只是縮短每段步數救不回來。見 `S5_frame0_fix.md`。）**
- **副作用：** SmolVLA 縮短後有 45 集從成功變失敗，bin-picking 從 46 降到 36/60。ACT 只有 11 集從成功變失敗。（2026-12-14 補充：S5 查到 SmolVLA 的評估有隨機性，環境完全沒變的任務重評一次也有約 18% 的集換成敗，所以這裡的「成功 → 失敗」與 bin-picking 的下降有一部分是這個雜訊。見 `S5_frame0_fix.md` 第 5 節。）
- **評估時間：** SmolVLA 變慢約 1.6 倍（約 17 分 → 28–30 分），因為推論次數變成 5 倍。ACT 在沒和別人的評估重疊的 2 次比 R 快（14 分 → 10–12 分），因為成功的集提早結束。S1 的評估都和另一個視窗的訓練共用 GPU，時間不能直接和 R 比（見第 6 節）。

## 1. 做了什麼

**名詞**：模型一次推論輸出一整段動作，長度是 `chunk_size`；實際拿去執行的是前 `n_action_steps` 個，執行完才再推論一次。`n_action_steps` 越小，模型越常重新看畫面、重新決定動作。

S0 發現 5 個任務的評估環境在第 0 幀顯示的物體或目標位置是錯的，第 1 步之後才跳到真正的位置。R 階段的 ACT 用第 0 幀的畫面決定前 100 步，SmolVLA 決定前 50 步。S1 只在評估時把每段縮短，訓練好的權重不變，看成功率會不會變。

| 模型 | `chunk_size` | R 的 `n_action_steps` | S1 的 `n_action_steps` | 同樣步數下的推論次數 |
|---|---|---|---|---|
| ACT | 100 | 100 | 25 | 4 倍 |
| SmolVLA | 50 | 50 | 10 | 5 倍 |

- checkpoint：R 階段 N=50 的 6 個（`course_ml/outputs/r/{act,smolvla}_n50_s{1000,1001,1002}/train/checkpoints/last/pretrained_model`），和 `R_all_seeds.md` 用的是同一批。
- 評估設定和 R 完全相同：10 個任務、每任務 20 集、`--eval.batch_size=5`、`--seed=1000`。只多加了 `--policy.n_action_steps`。
- 在 `S1_runs.csv` 中，`model` 欄填 `act_nas25`、`smolvla_nas10`，`note` 欄填 `n_action_steps=25` 或 `=10`。

完整指令（`course_ml/outputs/s1/<設定>/eval_cmd.txt`，以 SmolVLA seed 1002 為例；ACT 沒有 `--rename_map`，`n_action_steps=25`）：

```
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 lerobot-eval \
  --policy.path=course_ml/outputs/r/smolvla_n50_s1002/train/checkpoints/last/pretrained_model \
  '--rename_map={"observation.image": "observation.images.camera1"}' \
  --policy.n_action_steps=10 \
  --env.type=metaworld \
  --env.task=reach-v3,button-press-v3,drawer-open-v3,door-open-v3,bin-picking-v3,hammer-v3,box-close-v3,pick-place-v3,assembly-v3,shelf-place-v3 \
  --eval.n_episodes=20 --eval.batch_size=5 --seed=1000 --policy.device=cuda \
  --output_dir=course_ml/outputs/s1/smolvla_nas10_n50_s1002/eval
```

### 確認這個覆寫真的有效 ✅

1. `lerobot-eval` 用 `--policy.path` 載入設定時，會套用命令列上的 `--policy.*` 值。`/home/user/vla-work/miniforge3/envs/lerobot-mw/lib/python3.12/site-packages/lerobot/configs/eval.py`：

   ```python
   49         policy_path = parser.get_path_arg("policy")
   50         if policy_path:
   51             yaml_overrides = parser.get_yaml_overrides("policy")
   52             cli_overrides = parser.get_cli_overrides("policy") or []
   53             self.policy = PreTrainedConfig.from_pretrained(
   54                 policy_path,
   55                 revision=parser.get_pretrained_revision("policy"),
   56                 cli_overrides=yaml_overrides + cli_overrides,
   57             )
   ```

2. 推論時，兩個模型都從 `config.n_action_steps` 決定佇列長度與每段取幾個動作。
   - ACT：`.../lerobot/policies/act/modeling_act.py`

     ```python
     101             self._action_queue = deque([], maxlen=self.config.n_action_steps)
     121             actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
     ```

   - SmolVLA：`.../lerobot/policies/smolvla/modeling_smolvla.py`

     ```python
     175             ACTION: deque(maxlen=self.config.n_action_steps),
     283             self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])
     ```

3. 唯一的限制是 `n_action_steps` 不能大於 `chunk_size`（ACT `configuration_act.py:144`、SmolVLA `configuration_smolvla.py:114`，都是 `if self.n_action_steps > self.chunk_size: raise ValueError`）。25 ≤ 100、10 ≤ 50，符合。

4. 實際載入檢查（`course_ml/train_vla/s1_check_override.py`，用和 `lerobot-eval` 同一套參數解析，在 CPU 上建立策略後呼叫 `reset()`）：

   | 模型 | 參數 | `config.n_action_steps` | 佇列 `maxlen` |
   |---|---|---|---|
   | ACT | 不加 | 100 | 100 |
   | ACT | `--policy.n_action_steps=25` | 25 | 25 |
   | SmolVLA | 不加 | 50 | 50 |
   | SmolVLA | `--policy.n_action_steps=10` | 10 | 10 |

## 2. 整體成功率

| 模型 | 訓練 seed | 原本（R） | 縮短後（S1） | 差（百分點） |
|---|---|---|---|---|
| smolvla 50 → 10 | 1000 | 51.0%（102/200） | 63.0%（126/200） | +12.0 |
| smolvla 50 → 10 | 1001 | 51.0%（102/200） | 68.5%（137/200） | +17.5 |
| smolvla 50 → 10 | 1002 | 52.0%（104/200） | 68.5%（137/200） | +16.5 |
| smolvla 50 → 10 | 合計 | 51.3%（308/600） | 66.7%（400/600） | +15.3 |
| act 100 → 25 | 1000 | 57.5%（115/200） | 74.5%（149/200） | +17.0 |
| act 100 → 25 | 1001 | 61.0%（122/200） | 84.0%（168/200） | +23.0 |
| act 100 → 25 | 1002 | 57.5%（115/200） | 76.5%（153/200） | +19.0 |
| act 100 → 25 | 合計 | 58.7%（352/600） | 78.3%（470/600） | +19.7 |

## 3. 逐任務（3 個 seed 加總，每格 60 集）

「第 0 幀偏移」= S0 第 4 節查到第 0 幀位置錯誤的任務（`S0_stale_frame0.csv`）。

| 任務 | 第 0 幀偏移 | smolvla 50 | smolvla_nas10 | 差 | act 100 | act_nas25 | 差 |
|---|---|---|---|---|---|---|---|
| reach-v3 | 有 | 13/60 | 24/60 | +11 | 7/60 | 9/60 | +2 |
| button-press-v3 | 無 | 60/60 | 60/60 | +0 | 60/60 | 60/60 | +0 |
| drawer-open-v3 | 有 | 33/60 | 49/60 | +16 | 35/60 | 59/60 | +24 |
| door-open-v3 | 無 | 52/60 | 55/60 | +3 | 51/60 | 55/60 | +4 |
| bin-picking-v3 | 無 | 46/60 | 36/60 | −10 | 55/60 | 57/60 | +2 |
| hammer-v3 | 無 | 13/60 | 33/60 | +20 | 51/60 | 50/60 | −1 |
| box-close-v3 | 有 | 24/60 | 43/60 | +19 | 27/60 | 38/60 | +11 |
| pick-place-v3 | 有 | 30/60 | 50/60 | +20 | 22/60 | 46/60 | +24 |
| assembly-v3 | 有 | 23/60 | 27/60 | +4 | 9/60 | 53/60 | +44 |
| shelf-place-v3 | 無 | 14/60 | 23/60 | +9 | 35/60 | 43/60 | +8 |
| **受影響的 5 個任務** | | 123/300 | 193/300 | +70 | 100/300 | 205/300 | +105 |
| **不受影響的 5 個任務** | | 185/300 | 207/300 | +22 | 252/300 | 265/300 | +13 |

- ACT 增加最多的是 assembly（9 → 53）、drawer-open（35 → 59）、pick-place（22 → 46），都是受影響的任務。
- SmolVLA 在不受影響的任務中也有明顯變化：hammer +20、bin-picking −10。

## 4. 逐集配對（同一個 checkpoint、同一個評估位置，R 和 S1 各評一次）

| 模型 | 任務範圍 | 失敗 → 成功 | 成功 → 失敗 | 兩次都成功 | 兩次都失敗 |
|---|---|---|---|---|---|
| smolvla 50 → 10 | 全部 10 個 | 137 | 45 | 263 | 155 |
| smolvla 50 → 10 | 受影響的 5 個 | 90 | 20 | 103 | 87 |
| smolvla 50 → 10 | 不受影響的 5 個 | 47 | 25 | 160 | 68 |
| act 100 → 25 | 全部 10 個 | 129 | 11 | 341 | 119 |
| act 100 → 25 | 受影響的 5 個 | 110 | 5 | 95 | 90 |
| act 100 → 25 | 不受影響的 5 個 | 19 | 6 | 246 | 29 |

ACT 原本在不受影響的組已經 252/300，能進步的空間比受影響的組小很多。所以改用「原本失敗的集」當分母比較（由上表算出）：

| 模型 | 任務範圍 | 原本失敗的集 | 其中變成功 | 比例 | 淨增加（失敗→成功 − 成功→失敗）÷ 原本失敗 |
|---|---|---|---|---|---|
| act | 受影響的 5 個 | 200 | 110 | 55% | 53% |
| act | 不受影響的 5 個 | 48 | 19 | 40% | 27% |
| smolvla | 受影響的 5 個 | 177 | 90 | 51% | 40% |
| smolvla | 不受影響的 5 個 | 115 | 47 | 41% | 19% |

用這個比例看，受影響的組還是比較多，但不受影響的組也有 40% 左右的失敗變成功。這表示縮短每段動作數本身就有幫助（更常重新看畫面，任何偏差都能比較早修正），不只是修正第 0 幀的問題。🔶 這個實驗分不開這兩個效果，見第 7 節。

SmolVLA 的「成功 → 失敗」比 ACT 多很多（45 對 11）。🔶 一個可能的原因：SmolVLA 每次推論都從新的隨機雜訊開始產生動作，推論次數變成 5 倍，每段之間的動作比較不連貫；ACT 推論沒有隨機性。沒有查證。

## 5. drawer-open 與 reach「從未成功」的位置有沒有變

每格是 3 個 seed 中成功幾個。粗體 = R 階段 18 個設定（2 個模型 × N=10/25/50 × 3 個 seed）都沒成功的位置（`S0_per_episode.csv`）。「第 0 幀偏移」= 第 0 幀顯示位置和真正位置的距離（`S0_positions.csv`）。

### drawer-open-v3

| 集 | 第 0 幀偏移 (m) | R 18 個設定 | smolvla 50 | smolvla_nas10 | act 100 | act_nas25 |
|---|---|---|---|---|---|---|
| 1 | 0.064 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| 2 | 0.049 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| 3 | 0.002 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| **4** | 0.095 | 0/18 | 0/3 | 2/3 | 0/3 | 3/3 |
| 5 | 0.076 | 16/18 | 3/3 | 3/3 | 1/3 | 3/3 |
| **6** | 0.111 | 0/18 | 0/3 | 1/3 | 0/3 | 3/3 |
| 7 | 0.020 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| 8 | 0.025 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| **9** | 0.163 | 0/18 | 0/3 | 2/3 | 0/3 | 3/3 |
| 10 | 0.045 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| **11** | 0.177 | 0/18 | 0/3 | 0/3 | 0/3 | 2/3 |
| 12 | 0.040 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| **13** | 0.111 | 0/18 | 0/3 | 3/3 | 0/3 | 3/3 |
| 14 | 0.069 | 10/18 | 0/3 | 1/3 | 2/3 | 3/3 |
| **15** | 0.111 | 0/18 | 0/3 | 3/3 | 0/3 | 3/3 |
| 16 | 0.053 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| 17 | 0.070 | 9/18 | 0/3 | 3/3 | 3/3 | 3/3 |
| 18 | 0.064 | 16/18 | 3/3 | 2/3 | 2/3 | 3/3 |
| 19 | 0.044 | 18/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| **20** | 0.122 | 0/18 | 0/3 | 2/3 | 0/3 | 3/3 |

- 7 個從未成功的位置（第 4、6、9、11、13、15、20 集）：ACT 縮短後成功 **20/21** 次，只有第 11 集（偏移最大，0.177 m）有 1 個 seed 失敗。SmolVLA 縮短後成功 **13/21** 次，第 11 集 0/3、第 6 集 1/3。
- SmolVLA 縮短後還沒救回來的，集中在偏移最大的位置。
- 原本就全成功的 9 個位置，兩個縮短設定都沒有變差，只有 SmolVLA 第 18 集從 3/3 變成 2/3。

### reach-v3

| 集 | 第 0 幀偏移 (m) | R 18 個設定 | smolvla 50 | smolvla_nas10 | act 100 | act_nas25 |
|---|---|---|---|---|---|---|
| **1** | 0.136 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 |
| **2** | 0.238 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 |
| 3 | 0.079 | 13/18 | 3/3 | 3/3 | 1/3 | 1/3 |
| 4 | 0.155 | 3/18 | 0/3 | 2/3 | 0/3 | 0/3 |
| **5** | 0.179 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 |
| 6 | 0.210 | 3/18 | 0/3 | 0/3 | 0/3 | 0/3 |
| **7** | 0.120 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 |
| 8 | 0.110 | 4/18 | 0/3 | 2/3 | 0/3 | 0/3 |
| **9** | 0.217 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 |
| 10 | 0.141 | 8/18 | 0/3 | 0/3 | 1/3 | 0/3 |
| **11** | 0.095 | 0/18 | 0/3 | 2/3 | 0/3 | 0/3 |
| **12** | 0.165 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 |
| 13 | 0.121 | 3/18 | 0/3 | 3/3 | 0/3 | 0/3 |
| 14 | 0.049 | 17/18 | 3/3 | 3/3 | 3/3 | 3/3 |
| **15** | 0.106 | 0/18 | 0/3 | 0/3 | 0/3 | 0/3 |
| 16 | 0.052 | 8/18 | 1/3 | 3/3 | 2/3 | 3/3 |
| **17** | 0.122 | 0/18 | 0/3 | 3/3 | 0/3 | 1/3 |
| 18 | 0.223 | 2/18 | 0/3 | 0/3 | 0/3 | 1/3 |
| 19 | 0.043 | 10/18 | 3/3 | 0/3 | 0/3 | 0/3 |
| 20 | 0.099 | 14/18 | 3/3 | 3/3 | 0/3 | 0/3 |

- 9 個從未成功的位置：SmolVLA 縮短後成功 5/27 次（第 11 集 2/3、第 17 集 3/3），ACT 縮短後成功 1/27 次（第 17 集 1/3）。其他 7 個位置（第 1、2、5、7、9、12、15 集）在兩個縮短設定中都還是 0/3。
- 也有變差的位置：SmolVLA 第 19 集從 3/3 變成 0/3。

## 6. 評估時間與 GPU

| 設定 | 訓練 seed | R：eval_s | R：牆上時間 | S1：eval_s | S1：牆上時間 | S1 開始時 GPU 已用 (MiB) |
|---|---|---|---|---|---|---|
| smolvla 50 → 10 | 1000 | 1030 s | 17:23 | 1774 s | 29:52 | 4858 |
| smolvla 50 → 10 | 1001 | 1044 s | 17:42 | 1672 s | 28:07 | 4857 |
| smolvla 50 → 10 | 1002 | 1014 s | 17:05 | 1689 s | 28:28 | 2335 |
| act 100 → 25 | 1000 | 834 s | 14:04 | 706 s | 11:59 | 4784 |
| act 100 → 25 | 1001 | 807 s | 13:35 | 576 s | 9:49 | 4854 |
| act 100 → 25 | 1002 | 857 s | 14:28 | 959 s | 16:12 | 2335 |

- `eval_s` 是 `eval_info.json` 記錄的評估時間；牆上時間是 `eval_time.txt` 的開始與結束時間（`date +%s`）相減，包含載入模型。
- **R 和 S1 的 GPU 狀況不一樣。** R 的 6 個評估開始時 GPU 已用 733–882 MiB、使用率 0–1%（`course_ml/outputs/r/*/eval_baseline.txt`），等於只有自己在用。S1 的評估都在另一個視窗的 S 階段訓練佇列執行時跑：
  - seed 1000、1001 的 4 個評估，和 `smolvla_noexpert_n50_s1000` 的訓練重疊（訓練約用 4.8 GB）。
  - 另一個視窗的評估 `smolvla_noexpert_n50_s1000`（22:33:09–22:57:24，`course_ml/outputs/s/queue.log`）和我的 3 個評估重疊：`smolvla_nas10_n50_s1001` 的最後約 4 分鐘、`act_nas25_n50_s1002` 全程（22:37–22:53）、`smolvla_nas10_n50_s1002` 的前約 4 分鐘。兩個評估同時跑的那段時間 GPU 上有兩個評估。`act_nas25_n50_s1002` 比另外 2 個 ACT 慢（959 s 對 576–706 s），🔶 大概就是這個原因。
  - 所以 S1 的時間只能當參考，不能和 R 直接比。
- 🔶 SmolVLA 變慢的主因：推論次數變成 5 倍，每次推論都要跑完整的去噪流程。ACT 的推論很便宜，推論次數變成 4 倍的影響小於「成功的集提早結束、總步數變少」，所以沒和別人重疊的 2 次反而比 R 快。
- 機器 A 的 WSL 時鐘有時快約 9.3%（見 memory 與 `machines/DAL-WorkStation-9950X.md`），上面兩種時間都用 WSL 的時鐘，可能偏大。
- GPU 記憶體（`eval_nvsmi.csv`，每 0.5 秒記一次整張卡的用量，包含另一個視窗的程式）：

  | 設定 | 開始時 (MiB) | 評估期間峰值 (MiB) |
  |---|---|---|
  | act_nas25_n50_s1000 | 4784 | 5862 |
  | smolvla_nas10_n50_s1000 | 4858 | 6693 |
  | act_nas25_n50_s1001 | 4854 | 5855 |
  | smolvla_nas10_n50_s1001 | 4857 | 6427 |
  | act_nas25_n50_s1002 | 2335 | 3325 |
  | smolvla_nas10_n50_s1002 | 2335 | 6468 |

  峰值減開始時，ACT 約多 1.0 GB、SmolVLA 約多 1.6–1.8 GB。R 階段沒有記錄評估期間的 nvidia-smi（只有開始時的 `eval_baseline.txt`），所以沒有可以直接比的數字。🔶 這個相減不精確，因為另一個視窗的用量在評估期間也會變（`smolvla_nas10_n50_s1002` 期間另一個視窗從評估換成訓練）。整張卡最高 6693 MiB，遠低於 24 GB，沒有 WSL 溢出的問題。
- 反過來說，我的評估也可能讓另一個視窗同時記錄的 nvidia-smi 峰值多出約 1–2 GB。重疊的時段見上面。

## 7. 這代表什麼、不確定的地方

**這代表什麼**

- 第 0 幀位置錯誤的 5 個任務，R 階段的低成功率有很大一部分是評估設定造成的：模型用錯的畫面決定了很長一段動作。縮短每段動作數後，ACT 在這 5 個任務從 100/300 升到 205/300。
- 所以 R 階段「ACT 和 SmolVLA 哪個好」、「示範數量的效果」的結論，在這 5 個任務上會受 `n_action_steps` 影響。比較模型時要把這個設定一起報告。
- drawer-open 那 7 個「從未成功」的位置，不是模型學不會，而是被第 0 幀擋住：ACT 縮短後幾乎全部成功。

**不確定的地方**

- 🔶 這個實驗同時改了兩件事：「第 0 幀錯誤的影響範圍變小」和「更常重新看畫面」。不受影響的任務也有約 40% 的失敗變成功，所以兩者都有作用，但這裡分不開各佔多少。
- ❌ reach 縮短後幾乎沒變，失敗的主因還沒查。🔶 可能的方向：reach 的目標是一顆半徑 2 cm 的紅色小球，`pixels_agent_pos` 的觀測裡沒有目標座標，模型要從畫面讀出位置。另外 reach 的示範很短（中位數 44 幀），ACT 每段 100 步時，整個動作都在第一段就決定了。這些都沒有查證。**（2026-12-14 更正：S5 修正第 0 幀後 reach 升到 39/60，主因是第 0 幀。見 `S5_frame0_fix.md` 第 9 節。）**
- 每個 checkpoint 在每個位置只評一次。同一個設定重評一次，結果會不會一樣，沒有測（Meta-World 的物理模擬是確定的，ACT 推論也沒有隨機性；SmolVLA 有）。（2026-12-14 補充：S5 用不受影響的 5 個任務估計，ACT 重評 300 集有 3 集換成敗，SmolVLA 有 55 集。見 `S5_frame0_fix.md` 第 5 節。）
- 只試了一組縮短值（ACT 25、SmolVLA 10），沒有掃其他值。

**建議的下一步（提議，沒有做，要不要做請使用者與論文 Agent 決定）**

1. **分開兩個效果**：在 reset 之後補一次位置重算（`mujoco.mj_forward`），讓第 0 幀正確，再用 R 的原設定（ACT 100、SmolVLA 50）重評同一批 checkpoint。如果受影響的 5 個任務成功率接近 S1、不受影響的不變，就能確定第 0 幀是主因。做法需要改評估環境：可以改 LeRobot 的 `lerobot/sim/integrations/metaworld.py`（CLAUDE.md §6 第 10 條：要先問），或另寫一個不改套件的評估程式。（2026-12-14 已做，用不改套件的評估程式，結果見 `S5_frame0_fix.md`。）
2. 查 reach 失敗的原因：看幾支 reach 失敗影片，確認手臂是往哪裡走（往第 0 幀的錯誤位置、往別的地方，還是不動）。

## 8. 檔案與重現

| 檔案 | 內容 |
|---|---|
| `course_ml/results/S1_runs.csv` | 6 個設定 × 10 個任務 = 60 列，欄位同 `runs.csv` |
| `course_ml/results/eval_raw_s1/<設定>.json` | 6 份 `eval_info.json` 原檔（含逐集成功與否、影片路徑） |
| `course_ml/outputs/s1/<設定>/` | `eval_cmd.txt`、`eval_baseline.txt`、`eval_nvsmi.csv`、`eval_time.txt`、`eval_exit.txt`、`eval/`（影片）；不進 git |
| `course_ml/outputs/s1/queue.log` | 佇列紀錄（21:17:33 開始，23:22:00 結束，6 個都 `exit=0`） |
| `course_ml/train_vla/s1_check_override.py` | 第 1 節的覆寫檢查 |
| `course_ml/train_vla/s1_eval_queue.sh` | 評估佇列（tmux `s1_eval`，一次一個評估） |
| `course_ml/train_vla/s1_eval_to_csv.py` | 從 `eval_info.json` 寫 `S1_runs.csv` |
| `course_ml/train_vla/s1_tables.py` | 印出本檔第 2–6 節的表 |

重新產生本檔的表：

```
cd ~/vla-bringup
source course_ml/env_mw.sh
python course_ml/train_vla/s1_tables.py
```

影片已照 D 的規則複製到 `C:\Users\User\Desktop\Hong_Vla\course_ml_drive\01_videos\{act_nas25,smolvla_nas10}_n50_s{1000,1001,1002}\`，並更新了 `index.csv`。
