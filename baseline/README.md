# 成員 B｜MT50 狀態向量基線

作者為成員 B。2026-12-13 依組內共用清單完成 10 個任務。[實驗報告與 reach 對照](../results/B_state/REPORT.md) · [共用結果表](../results/runs.csv)

## 12/14 至 12/16 的 S5 實驗

成員 B 使用同一份分組，以 A 的 [S5 程式](../train_vla/s5_eval_frame0_fixed.py) 為準。每集 reset 後執行 `mj_forward`，重建前一幀及目前觀測，不增加模擬步數。訓練示範維持原檔。以下指令在 repo 根目錄、啟用專案環境後執行，會更新 [S5 結果](../results/B_state/S5/)。

```powershell
python -B -m baseline.positions
python -B -m baseline.s5 --workers 8
python -B -m baseline.run --fresh-frame --workers 10 --manifest data/splits.csv --output-dir results/B_repeat_S5
python -B -m baseline.s5_summary --baseline-dir results/B_repeat_S5
python -B -m baseline.s5_plot
```

- `positions` 依任務和 seed 比較 A 的物體及目標 xyz，另檢查修正後的場景位置與前一幀。結果存入 positions.csv。
- `s5` 在每個 N、訓練 seed 下合併十任務的所有選定幀。以合併資料標準化 39 維狀態，依 [PROJECT_TASKS](dataset.py) 順序附加未標準化的 10 維 one-hot。每個設定只擬合一個 49→64→64→4 模型，逐任務評估。單任務對照維持 39 維輸入，每個任務各自標準化、擬合。兩種模型在 N=50 另做遮蔽組，訓練與每步推論皆先將狀態索引 36–38 設為 0，保留物體和手臂資訊。
- `run --fresh-frame` 啟用 S5 重置方式。每次重跑請指定新的輸出目錄。12/16 原始結果存於 [S5/baselines](../results/B_state/S5/baselines/)，涵蓋 240 列結果和 4,800 回合。
- `s5_summary` 預設讀取已提交的 S5/baselines。驗證兩批 B 結果的 seed、步數與成功數，對 12/14 及 12/16 重複的 600 回合逐一檢查步數和成敗，合併只計一次。另讀取 A 的 S5_runs.csv 中標準 ACT、SmolVLA、X-VLA 的三種示範數。畫圖時選取 task=all 看總體，或排除 all 看各任務。kNN 和 Ridge 各跑一次，未使用的 seed 欄位留空。
- `s5_plot` 以 summary.csv 和已提交的模型參數表繪製 [S5 圖](../results/B_state/S5/demo_count_curve.png)。繪圖環境為 Matplotlib 3.11.2 與微軟正黑體。

## 原始 R 階段的訓練與評估

- **任務**　easy 為 reach、button-press、drawer-open、door-open，medium 為 bin-picking、hammer、box-close，hard 為 pick-place、assembly，very hard 為 shelf-place。環境名稱均以 `-v3` 結尾。
- **資料與選集**　預設讀取 [data/splits.csv](../data/splits.csv)，並用 `data/episodes.csv` 核對 NPZ 的 task_id、episode_index 和每集幀數。每任務依 episode_index 遞增取前 10、25、50 集。訓練使用新版 `action_clipped`，已核對其數值與舊版動作裁切結果逐值一致。
- **模型輸入輸出**　每筆狀態包含當前步 18 維、前一步 18 維和目標 xyz 三維。每步的 18 維包括手臂末端 xyz、夾爪開合，以及最多兩個物件的位置與四元數。每個模型預測四維連續動作。訓練標籤先用 `np.clip` 裁到 [-1, 1]，推論時亦按照模擬器的動作範圍裁切。
- **擬合設定**　每個任務與示範數分別擬合模型，標準化統計量只來自所選訓練集，尺度下限為 0.001。kNN 以歐氏距離找 5 個近鄰並平均動作，Ridge 的 α 為 1，標準 MLP 有兩個 64 單元的 ReLU 隱藏層。MLP 使用 Adam、學習率 0.001、batch size 128、最多 300 epoch。
- **重複評估**　MLP 的訓練 seed 為 1000、1001、1002。kNN 和 Ridge 為確定性方法，各擬合一次。每次評估均使用相同的 20 個 reset seed（1000–1019），每回合最多 500 步，任一步出現 `info["success"] == 1` 就記一次成功。主要指標為每個任務的成功回合比例，再對任務等權平均。
- **模型大小與非線性**　以每任務 50 條示範比較兩層 32 單元、兩層 64 單元及三層 64 單元的 ReLU 網路。移除 activation 的對照維持兩層 64 單元、相同訓練方式與 seed。

## 在 Windows 重跑

在 repo 根目錄執行。這台電腦的環境使用 Meta-World 3.0.0 與 MuJoCo 3.3.0。[套件版本](requirements.txt)

```powershell
$mt50Python = 'C:\Users\Public\Documents\MT50-venv\Scripts\python.exe'
& $mt50Python -B -m baseline.run --tasks pick-place-v3 --demos 10 --train-seeds 1000 --output-dir results/pick_place_check
& $mt50Python -B -m baseline.run --workers 8 --output-dir results/baseline_B_repeat
```

每次執行指定新的輸出資料夾，保留該次的分組、模型大小和逐回合結果。共用表以 `who=B` 選取本組資料，主實驗的模型名稱為 `knn`、`ridge`、`mlp`。其餘三種 MLP 變體僅用於 50 條示範的對照。
