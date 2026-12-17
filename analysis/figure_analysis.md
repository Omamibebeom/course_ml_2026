# 圖表解讀｜Meta-World S5

各標題連到 300 DPI PNG 與向量 PDF。N 是每任務示範數。除另註外，S5 使用三個訓練種子 1000–1002，每個任務各 20 個固定起點。[影像原始紀錄](../results/eval_raw_s5/) 與[狀態逐回合紀錄](../results/B_state/S5/rollouts.csv) 經 [compute_metrics.py](compute_metrics.py) 彙整。[統計方法](statistical_analysis.md) 說明各區間的推論對象。

## Fig01 示範數與成功率

[PNG](figures/Fig01.png) · [PDF](figures/Fig01.pdf)

[model.csv](tables/model.csv)、[seed.csv](tables/seed.csv) 的四個正式模型。大標記為三個種子的平均，小點為各種子，誤差棒為固定位置下 n=3 的探索性 t 95% 區間。橫向位移只用於分開標記。N=10 時多任務 MLP 平均最高（68%），但種子分數從 56.5% 到 77%。ACT 從 56.33% 升至 82%。區間未涵蓋重新抽取示範或任務的變異。適合正文與簡報主圖。

## Fig02 N=50 逐任務成功率

[PNG](figures/Fig02.png) · [PDF](figures/Fig02.pdf)

[task.csv](tables/task.csv) 每點為同一任務三種子平均，垂直錯開以避免遮蔽。button-press 和 drawer-open 四個策略均達 100%，hammer 則從 SmolVLA 20% 到多任務 MLP 100%。天花板分數仍只涵蓋觀察過的起點。此圖顯示哪些任務出現差距，不能識別控制失敗機制。

## Fig03 三種資料量的熱圖

[PNG](figures/Fig03.png) · [PDF](figures/Fig03.pdf)

[task.csv](tables/task.csv) 的 10 任務 × 4 模型 × 3 種 N，所有色階固定 0–100%。ACT 在 assembly 由 26.7% 升至 78.3%、91.7%，多任務 MLP 同一列為 11.7%、0%、13.3%。部分任務沒有單調增長，顏色只表達平均。查閱 [task_seed.csv](tables/task_seed.csv) 可追溯各格的種子與 Wilson 區間。適合放入附錄或任務分析頁。

## Fig04 第 0 幀修正前後

[PNG](figures/Fig04.png) · [PDF](figures/Fig04.pdf)

[舊版 runs.csv](../results/runs.csv) 與 S5 影像逐任務均值依模型、N、訓練種子和任務對齊，見 [frame0.csv](tables/frame0.csv)。N=50 時 ACT 從 58.67% 變為 82.00%，SmolVLA 從 51.33% 變為 60.67%，X-VLA 從 49.17% 變為 56.67%。虛線僅供診斷。依[修正紀錄](../results/S5_frame0_fix.md)，生成式策略重新評估時的動作雜訊也可能改變，差值不完全等於畫面修正的純效果。

## Fig05 受影響與未受影響任務

[PNG](figures/Fig05.png) · [PDF](figures/Fig05.pdf)

依 [S5_frame0_check.csv](../results/S5_frame0_check.csv) 每個任務的 old_frame0_shift_m 最大值是否大於零分組，與成功率無關。受影響的是 assembly、box-close、drawer-open、pick-place、reach，其餘為 bin-picking、button-press、door-open、hammer、shelf-place。取 [frame0.csv](tables/frame0.csv) 的 N=50，每柱 5 任務 × 3 種子 × 20 集。ACT 受影響組 33.33% → 81.00%，其餘 84.00% → 83.00%。兩組任務難度不同，宜比較各組自身變化。適合說明評估修正的重要性。

## Fig06 目標座標消融

[PNG](figures/Fig06.png) · [PDF](figures/Fig06.pdf)

[狀態逐回合表](../results/B_state/S5/rollouts.csv)、[配對差值](tables/state_paired.csv)。N=50 時單任務與多任務 MLP 保留目標座標分別比歸零高 16.67 和 11.17 個百分點。[S5 特徵處理](../baseline/s5.py) 在訓練和推論均將狀態第 36:39 索引歸零。這項結果無法估算只在推論時移除目標的效果。適合正文消融分析。

## Fig07 動作專家初始化

[PNG](figures/Fig07.png) · [PDF](figures/Fig07.pdf)

[model.csv](tables/model.csv) 與 [seed.csv](tables/seed.csv) 的 smolvla_f0fix、smolvla_noexpert_f0fix。VLM 凍結，N=10 時預訓練與隨機頭為 55% 與 52%，N=50 時為 60.67% 與 59.83%。依相同訓練種子編號相減，低 N 三次均為正，高 N 為 −2.5、0、+5.0 點。未測 N=25 的隨機頭，無法確認增益隨 N 遞減。適合回答預訓練研究問題。

## Fig08 延長訓練

[PNG](figures/Fig08.png) · [PDF](figures/Fig08.pdf)

[model.csv](tables/model.csv) 僅取 act_long_f0fix 與 smolvla_long_f0fix。N=50、seed 1000，每點 200 集。ACT 在 49k、98k、147k 步為 83%、77.5%、83.5%。SmolVLA 在 20k、40k、60k 步為 58.5%、67%、68%。依 [S3 排程說明](../results/S3_long_training.md)，ACT 固定學習率，SmolVLA 長跑在 30k 步後維持最低學習率。圖中沒有接入一般短跑 checkpoint。每條線僅來自一次訓練，不能估計跨種子變異。

## Fig09 ACT 與多任務 MLP 的任務差值

[PNG](figures/Fig09.png) · [PDF](figures/Fig09.pdf)

[task.csv](tables/task.csv) 的 N=50，正值代表 ACT 較高。assembly 為 55/60 對 8/60，相差 +78.33 個百分點。總差為 +17/600，即 +2.83 點。移除 assembly 後為 −30/540，即 −5.56 點。這是任務組成敏感度分析，保留全部十項作為正式比較。適合簡報說明平均分數如何受單一任務影響。

## Fig10 舊版 MLP 架構消融（Pre-fix）

[PNG](figures/Fig10.png) · [PDF](figures/Fig10.pdf)

只用 [修正前 runs.csv](../results/runs.csv) 的 N=50 單任務 MLP，架構依 [models.py](../baseline/models.py)，見 [prefix_architecture.csv](tables/prefix_architecture.csv)。兩層 32、兩層 64、三層 64 的 ReLU 成功率依序為 78.67%、77.83%、80.50%。兩層 64 改為 identity 後為 55%。相同寬度與深度的 activation 差距大於此組寬度變動。只適合標記舊版的附錄，禁止併入 S5 主排名。

## Fig11 參數與訓練成本

[PNG](figures/Fig11.png) · [PDF](figures/Fig11.pdf)

[成本表](tables/cost.csv) 取 [R_configs.csv](../results/R_configs.csv)、[S_configs.csv](../results/S_configs.csv) 的 train_time_s，排除評估時間。每模型涵蓋三種 N × 三個種子，各九次。依 [A 草稿表 2](../report_draft_A.md)，總參數／可訓練參數為 ACT 52M／52M、SmolVLA 450M／100M、X-VLA 879M／879M。ACT 的 ImageNet 影像骨幹亦參與訓練。

九次平均牆鐘時間依序為 70.83、69.94、72.84 分鐘。依 [S4 紀錄](../results/S4_xvla.md)，X-VLA 種子 1000 同時執行其他工作，圖中橙色菱形保留這三次。其餘六次平均 68.58 分鐘。牆鐘時間可能受 WSL 時鐘及負載影響，不能直接等同 FLOPs 或能源消耗。

多任務 MLP 依 [S5 輸入](../baseline/s5.py)、[網路架構](../baseline/models.py) 和 [B 參數記錄](../results/B_state/model_sizes.csv) 推算，39 維狀態加 10 維任務碼，兩層 64、輸出 4，含偏差共 (49+1)×64 + (64+1)×64 + (64+1)×4 = 7,620 個參數，全部可訓練。S5 未保存多任務擬合時間，未以舊版單任務計時替代。
