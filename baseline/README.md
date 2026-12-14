# 成員 B｜MT50 狀態向量基線

作者為成員 B。2026-12-13 依組內共用清單完成 10 個任務。[實驗報告與 reach 對照](../results/B_state/REPORT.md) · [共用結果表](../results/runs.csv)

## 訓練與評估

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
