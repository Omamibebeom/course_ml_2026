# 成員 C｜實驗分析與報告

我負責核對各組實驗結果、分析示範數量與預訓練的關係、整理文獻，以及準備報告和簡報素材。A、B 要整合正文時，請先看下方主表及[中文比較草稿](literature/comparison_with_prior_work_zh.md)。分工與待確認事項見[進度摘要](MEMBER_C_PROGRESS.md)。

## 先讀這裡

- **報告正文**可引用 [S5 統計主表及區間](statistical_analysis.md)、[Fig01–11 圖表解讀](figure_analysis.md) 與 [Fig12–14 失敗案例](failure_analysis/failure_analysis.md)。完整圖組共 14 張，各提供 300 DPI PNG 及 PDF。
- **簡報**可搭配 Fig01 的學習曲線、Fig09 的 assembly 差異與 [Fig14 逐格案例](failure_analysis/figures/Fig14.png)。ACT 使用 ImageNet 預訓練影像骨幹。
- **版本**採本分支基底 `98f3452` 的實驗資料。Fig10 是修正前的單任務 MLP 消融。另一分支 main 的 `9ad720d` 已增加 B 的 S5 單任務基線與架構重評，這次未合併該更新。請勿將 Fig10 標成 S5 或併入正式排名。

## 獨立審查與重現結果

第一次獨立審查回報 84 份 JSON 共 16,800 回合、8,400 筆狀態紀錄與原始彙總一致，58 筆文獻數值均通過核對。這些總數包含舊版與消融。S5 的統計腳本另逐一核對 390 列影像與 180 列狀態模型結果。

本次重新盤點與計算的結果如下。

|檢查|結果|範圍|
|---|---|---|
|影片配對|1,600 筆影片索引與原始 JSON 一致|R 400、S1 600、S5 600。每任務每設定只有前 10 集影片|
|抽樣|固定 random seed 42 重現 62 筆，順序及路徑一致|S5、N=50，ACT 29 支、SmolVLA 33 支，含 20 支成功對照|
|分類統計|192 筆計數、分母與比例一致|含模型及任務合計列，並非 192 支影片。42 支失敗中 35 支可分類，7 支待人工確認|

已分類失敗中抓取失敗占 15/35。此比例只適用於已檢視且可分類的樣本。核對計數無法取代第二位標註者的獨立視覺複核。缺少 X-VLA 影片。狀態模型已完成固定訓練種子的配對位置 bootstrap，影像跨模型的逐回合配對 bootstrap 仍缺完整 reset seed 證據。

## 已完成的範圍

- 從原始逐回合紀錄核對 S5 正式模型、消融與延長訓練。計算單任務單種子 Wilson 95% 區間、三種子探索性 t 95% 區間與狀態模型的配對位置 bootstrap。
- 完成 8 份 CSV、11 張英文圖（各有 300 DPI PNG 與 PDF）、繁體中文統計與逐圖解讀。文獻筆記、58 筆原文分數與中英文比較草稿保留原版。
- 實際 S5 任務為 reach-v3、button-press-v3、drawer-open-v3、door-open-v3、bin-picking-v3、hammer-v3、box-close-v3、pick-place-v3、assembly-v3、shelf-place-v3。以 [S5_runs.csv](../results/S5_runs.csv) 和 [S5 狀態逐回合表](../results/B_state/S5/rollouts.csv) 為準。

## 目錄與檔案用途

以下是 member-c-analysis 分支的分析成果。原始論文只留在本機，筆記已連至同版 arXiv 原文。

```text
analysis/
├── README.md
├── MEMBER_C_PROGRESS.md
├── TEAM_MESSAGE.md
├── compute_metrics.py
├── plot_results.py
├── statistical_analysis.md
├── figure_analysis.md
├── tables/    （下表列出 8 份 CSV）
├── figures/   （Fig01 至 Fig11，各含 .png 與 .pdf）
├── failure_analysis/    （影片盤點、逐案紀錄、時序影格與 Fig12–14）
└── literature/
    ├── ACT_review.md
    ├── SmolVLA_review.md
    ├── XVLA_review.md
    ├── comparison_with_prior_work_zh.md
    ├── comparison_with_prior_work_en.md
    ├── literature_comparison.csv
    └── references.bib
```

|檔案|內容與使用時機|
|---|---|
|[README.md](README.md)|找正式數字、重算步驟及圖表建議|
|[MEMBER_C_PROGRESS.md](MEMBER_C_PROGRESS.md)|查看目前進度與需要 A、B 確認的項目|
|[TEAM_MESSAGE.md](TEAM_MESSAGE.md)|分支上傳後可貼到 LINE 的通知草稿|
|[ACT_review.md](literature/ACT_review.md)|說明 CVAE、動作分段、時間集成及雙臂任務終點|
|[SmolVLA_review.md](literature/SmolVLA_review.md)|核對 MT50 難度分組、預訓練條件及真機部分得分|
|[XVLA_review.md](literature/XVLA_review.md)|說明跨平台軟提示、控制介面與各 benchmark 指標|
|[comparison_with_prior_work_zh.md](literature/comparison_with_prior_work_zh.md)|中文結果與討論草稿，含模型主表、動作頭消融表及比較限制|
|[comparison_with_prior_work_en.md](literature/comparison_with_prior_work_en.md)|學術英文版本，供英文摘要、簡報或正文引用|
|[literature_comparison.csv](literature/literature_comparison.csv)|依模型、環境、分組查原文分數，source 欄記載出處。分組與平均並存，勿整欄取平均|
|[references.bib](literature/references.bib)|三篇論文的 BibTeX、作者與版本連結|

## S5 正式結果

N 為每任務示範數。每格是成功集數（成功率），分母均為 10 項任務 × 20 集 × 3 個訓練種子（1000–1002）＝600。增幅依原始計數計算。影像列取自 [S5_runs.csv](../results/S5_runs.csv)，狀態列取自 [B_state/S5/summary.csv](../results/B_state/S5/summary.csv)。

|模型|N=10|N=25|N=50|10→50 增幅（百分點）|
|---|---:|---:|---:|---:|
|ACT|338（56.33%）|459（76.50%）|492（82.00%）|+25.67|
|SmolVLA|330（55.00%）|348（58.00%）|364（60.67%）|+5.67|
|X-VLA|334（55.67%）|329（54.83%）|340（56.67%）|+1.00|
|多任務 MLP|408（68.00%）|454（75.67%）|475（79.17%）|+11.17|

- **樣本效率。** N=10 時影像策略最多差 8/600，未觀察到機器人預訓練模型穩定領先。ACT 隨 N 增加的提升最大。ACT 的 ResNet18 使用 ImageNet 權重，其餘策略參數隨機初始化，詳見 [A 草稿表 2](../report_draft_A.md)。
- **預訓練消融。** [S5_runs.csv](../results/S5_runs.csv) 的 smolvla_noexpert_f0fix 在 N=10、50 各為 312、359 次成功。保留預訓練動作頭分別多 18、5 次，即 +3.00、+0.83 個百分點。這是修正後的延伸對照，見 [S_summary.md 第 1 節](../results/S_summary.md)。
- **任務組成。** N=50 時 ACT 比多任務 MLP 多成功 17 集，但 assembly 單項就多 47 集（55 對 8，各 60 集）。其餘任務合計 MLP 多成功 30 集。MLP 另可直接讀取目標座標，見 [B 的分析](../results/B_state/REPORT.md)。這項拆解只能定位差距，無法判定逐集失敗原因。

## 三篇文獻如何引用

|文獻與原文位置|可引用的發現與限制|
|---|---|
|ACT 頁 4–5、8 表 I|雙臂交接使用腳本與人類示範的完成率分別為 86% 與 50%。原文結合多次預測，本地 ACT 每段執行完才重新觀測，任務與控制方式均有差異。|
|SmolVLA 頁 8、10–11 表 2|0.45B 的 MT50 平均為 57.3%，每任務 50 條示範、10 次二元評估。原文模擬僅繼承 VLM 且每步重新觀測。專題用機器人預訓練權重、10 項任務、每段執行 50 步。主表 60.67% 無法證明超越原文。|
|X-VLA 頁 8–9 表 2|約 290K 集跨平台預訓練後，LIBERO 平均 98.1%。表中未列 Meta-World，不能將分數直接排入本專題主表。|

各論文頁碼與版本見上方筆記。本地控制與初始化設定見 [A 草稿表 2](../report_draft_A.md)。

## 重算方式與原始資料

[第 0 幀修正紀錄](../results/S5_frame0_fix.md) 說明重置後如何更新模擬狀態並重建觀測。[週報](../weekly_progress_2026-12-15.md) 記載資料凍結範圍。正式比較只使用下方精確識別碼。舊值僅供修正前後比較或明確標記的舊版消融。延長訓練與動作頭消融另列。

在專案根目錄使用 PowerShell。虛擬環境需有 NumPy、pandas、SciPy、Matplotlib。下列程式只讀取來源並覆寫 analysis/ 下的衍生表格與圖檔。

```powershell
.venv/Scripts/python.exe -B analysis/compute_metrics.py
.venv/Scripts/python.exe -B analysis/plot_results.py
```

[compute_metrics.py](compute_metrics.py) 直接讀取 [S5 影像 JSON](../results/eval_raw_s5/) 及 [B 的逐回合 CSV](../results/B_state/S5/rollouts.csv)，核對兩份 runs 表。[plot_results.py](plot_results.py) 接著使用下列表格。checkpoint 為 0 表示一般設定，long 以步數區別。

|輸出|用途|
|---|---|
|[task_seed.csv](tables/task_seed.csv)|各任務、模型、N、種子與 checkpoint 的成功率及 Wilson 95% CI|
|[seed.csv](tables/seed.csv)|各種子的十任務均值及跨任務樣本標準差|
|[task.csv](tables/task.csv)|各任務的跨種子均值及樣本標準差|
|[model.csv](tables/model.csv)|各模型設定的跨種子平均、SD、探索性 Student’s t 95% CI|
|[state_paired.csv](tables/state_paired.csv)|固定訓練種子後，狀態模型 N=50 的配對位置 bootstrap|
|[frame0.csv](tables/frame0.csv)|修正前後逐任務對照，限 Fig04、05|
|[prefix_architecture.csv](tables/prefix_architecture.csv)|修正前單任務 MLP 架構對照，限 Fig10|
|[cost.csv](tables/cost.csv)|影像模型訓練時間、參數量與併行工作註記|

## 報告與投影片

[統計分析](statistical_analysis.md) 提供正式估計、公式與前提。[逐圖解讀](figure_analysis.md) 逐張列出 PNG／PDF、來源、條件與限制。印刷使用 PDF，投影片可用 PNG。

- 正文建議採 Fig01 示範量曲線、Fig06 目標座標消融、Fig07 動作頭消融。Fig02 比較 N=50 任務，Fig03 呈現三種 N 的完整熱圖。
- 投影片建議以 Fig05 解釋修正必要性，再用 Fig01、Fig09 說明整體趨勢與 assembly 的影響。Fig04 提供修正前後全曲線。
- Fig08 僅含 seed 1000 的延長實驗。Fig10 是 Pre-fix 舊版 MLP 消融，限附錄。Fig11 可解釋時間預算及訓練參數差異。舊版 kNN、Ridge 不列入 S5 排名。

## 研究限制與待辦

n=3 的 t 區間固定任務與測試位置，區間重疊不是顯著性檢定。600 集重用 200 個位置。影像 JSON 缺逐項 reset seed，待取得對應版評估器或順序紀錄後才能驗證影像配對。狀態配對區間只描述位置變異。不同策略的輸入、更新量、動作段長及低 N 使用完整資料正規化等限制見 [A 草稿](../report_draft_A.md)。已完成影片樣本的可見現象判讀。因果機制仍需接觸與位姿紀錄，最終報告與投影片待整合。

## 失敗案例分析｜S5、N=50

[中文分析與重跑指令](failure_analysis/failure_analysis.md) · [English](failure_analysis/failure_analysis_en.md) · [影片盤點](failure_analysis/video_inventory.csv) · [未配對清單](failure_analysis/unmatched_videos.csv)

1,600 支影片均核對匯出索引與 JSON。每項設定只錄前 10 回合，尚不能確認完整 20 回合的跨模型配對。以固定種子 42 抽選並檢視 62 支 S5 影片的影格序列（ACT 29、SmolVLA 33）。其中 20 支成功對照、35 支可判讀失敗、7 支需人工複核。X-VLA 無影片。比例只描述可判讀失敗樣本。

- [抽樣表](failure_analysis/sample.csv)、[逐案觀察](failure_analysis/failure_cases.csv)、[分組統計](failure_analysis/failure_case_summary.csv) 及 [104 份時序圖](failure_analysis/contact_sheets/) 可追溯來源。
- [Fig12 失敗類型](failure_analysis/figures/Fig12.pdf) 與 [Fig13 模型及任務](failure_analysis/figures/Fig13.pdf) 適合正文或附錄。[Fig14 代表案例](failure_analysis/figures/Fig14.png) 適合簡報。PDF 和 300 DPI PNG 皆在 failure_analysis/figures/。
- [extract_frames.py](failure_analysis/extract_frames.py) 盤點抽樣，[review_cases.py](failure_analysis/review_cases.py) 保存本次視覺判讀並彙整，[plot_failures.py](failure_analysis/plot_failures.py) 製圖。需額外安裝 OpenCV 並保留 course_ml_drive 的本機路徑。GitHub 僅附選樣影格，未附影片與 Drive 索引。重跑擷取及 Fig14 時需另備原始影片。
