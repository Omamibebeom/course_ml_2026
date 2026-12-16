# 失敗案例分析｜S5、每任務 50 條示範

共檢視 **62 支影片的影格序列**。42 支評估失敗中，35 支可辨識主要現象，7 支待人工複核。另有 20 支成功對照。最常見的是抓取失敗（15/35），其次是操作未完成（8/35）。**分母只包含這次抽樣且可判讀的失敗案例**。這些比例不能外推到任何模型的全部 600 次評估，也不能用於推算模型成功率。

## 影片來源與配對

以 OpenCV 在本機遞迴搜尋 course_ml_drive 的 MP4、AVI、MOV、MKV、WEBM，不分大小寫。找到 1,600 支影片，全部可讀取幀數及 FPS，長度 0.3625–6.25 秒。duration 為幀數除以影片 FPS，單位秒。每支影片在 [video_inventory.csv](video_inventory.csv) 占一列，包含原始相對路徑、任務、模型、設定、訓練種子、回合、階段、結果與 JSON 證據路徑。[unmatched_videos.csv](unmatched_videos.csv) 只有欄名。

|階段|ACT|SmolVLA|用途|
|---|---:|---:|---|
|R_pre_fix|200|200|修正前原設定，僅盤點|
|S1_pre_fix|300|300|修正前縮短執行段，僅盤點|
|S5_fixed|300|300|修正後原設定，作為抽樣來源|

依 [d_drive_folder.py](../../train_vla/d_drive_folder.py) 與 course_ml_drive/01_videos/index.csv 回查 [eval_raw](../../results/eval_raw/)、[S1](../../results/eval_raw_s1/)、[S4](../../results/eval_raw_s4/) 和 [S5](../../results/eval_raw_s5/) 的 per_task。匯出程式只複製 video_paths 列出的影片，檔名 ep01 對應原始 eval_episode_0.mp4 與 successes[0]。逐筆核對設定、任務、序號、索引結果及檔名，S5 另比對全部 20 筆成功旗標總和與 [S5_runs.csv](../../results/S5_runs.csv)。1,600 個本機路徑與 1,600 個 JSON 原始影片路徑均唯一。

每任務每設定 20 個結果只附前 10 個影片，沒有為第 11–20 回合建立虛擬影片。eval_episode 由 1 起算。reset_seed_index 沿用匯出索引的 1000–1009，這能核對複製與標籤，未獨立還原外部評估器所有 20 回合的模擬器種子順序。現有影片不能補足跨模型的全回合配對 bootstrap。S4 與 S5 雖有 X-VLA 結果，但資料夾內沒有其影片，不能推斷其失敗分布。

## 抽樣與判讀方法

限定 S5_fixed、N=50、五個指定任務，候選共 300 支。按 hammer、shelf-place、bin-picking、door-open、assembly 順序，任務內按 ACT、SmolVLA、X-VLA 分組。各組合併訓練種子 1000–1002，依 video_path 排序，再用同一個 Python random.Random(42) 依序不放回抽取至多 5 支失敗、2 支成功。ACT 的 bin-picking、assembly 分別只有 3、1 支失敗影片，SmolVLA 的 door-open 只有 3 支，全部保留。未以報酬、影片長度或失敗程度篩選。[sample.csv](sample.csv) 保留原始抽樣與幀號。

每支解碼完整影片，取 12 個等距幀、正中間幀，另按工作區相鄰畫面差異補足 16 幀，涵蓋首尾。已實際查看所有樣本的時序影格及動作區域，對失敗案例再密集檢視接觸與分離時段。每支有一份帶時間戳記的 [contact sheet](contact_sheets/)，每支失敗另有一份 12 幀的 Cxx_detail.jpg。時間按影格編號除以 FPS（樣本均為 80 fps），event_seconds 為觀察窗口。影格檢視並未逐幀標註整段影片。

[failure_cases.csv](failure_cases.csv) 將可見現象 observed_zh、待驗證假設 hypothesis_zh、人工複核需求分欄。confirmed 表示本次視覺判讀有足夠證據，未經第二位標註者驗證。每個失敗只記一個主要現象。無法分辨相鄰類型時標 needs_review，主類留白。成功對照保留原始評估標記。影片內容不能證明模型內部推理、接觸力或特定訓練原因。

|判讀類型|操作定義|例數與占比|
|---|---|---:|
|Failure to Reach|未接近操作對象|0|
|Grasp Failure|夾爪接近或閉合，離開時物件仍在原處，未見明確提起|15（42.86%）|
|Object Dropped|物件清楚隨夾爪抬升後脫離下落|7（20.00%）|
|Incorrect Direction|可確認持續向相反方向操作|0|
|Misalignment|已搬運至目標附近，但孔與柱等位置或姿態錯開|5（14.29%）|
|Oscillation|明顯反覆往返且主導未完成的過程|0|
|Incomplete Manipulation|已帶動對象，但未達成功而停止推進|8（22.86%）|
|Other / Uncertain|可辨識的其他現象另記，未確認者不進入分母|0|

零件數只表示未指定為主要類型。42 支失敗影片均為 500 幀（6.25 秒）。原始紀錄沒有逐集 terminated／truncated 原因，故 reached_500_frames=1，timeout=unknown。長度與達到回合上限相容，未將其視為已確認 timeout 或重複計為失敗原因。

## 模型及任務分布

|模型|檢視|成功對照|失敗|待確認|可判讀|抓取失敗|掉落|錯位|未完成|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|ACT|29|10|19|3|16|5|5|1|5|
|SmolVLA|33|10|23|4|19|10|2|4|3|

|任務|檢視|可判讀失敗|待確認|可見現象|
|---|---:|---:|---:|---|
|hammer-v3|14|7|3|5 支提起後掉落，2 支未形成穩定抓取|
|shelf-place-v3|14|8|2|6 支抓取失敗，2 支藍塊掉落|
|bin-picking-v3|12|7|1|7 支綠塊未被帶出紅盒|
|door-open-v3|12|8|0|8 支門板已轉動但未達成功|
|assembly-v3|10|5|1|5 支環件靠近紅柱後偏斜或錯位|

逐模型、逐任務的數量及百分比見 [failure_case_summary.csv](failure_case_summary.csv)。all 為合計列，不得與明細再相加。percent_confirmed 以同組 confirmed_failures 作分母，無可用影片時留空。樣本中 SmolVLA 的抓取失敗為 10/19，ACT 為 5/16。每組設有上限、只有前半回合有影片、種子及任務組成未平衡，不能據此斷言某模型的抓取能力較弱。ACT 使用 ImageNet 預訓練影像骨幹。

## 圖表與可核對的案例

- Fig12 [PNG](figures/Fig12.png) · [PDF](figures/Fig12.pdf) 以各模型可判讀失敗為分母。Fig13 [PNG](figures/Fig13.png) · [PDF](figures/Fig13.pdf) 呈現各任務件數，另列成功和未決。
- Fig14 [PNG](figures/Fig14.png) · [PDF](figures/Fig14.pdf) 從已判讀樣本中各挑一例示意，畫面裁切至工作區。這四例不另計次數。

|案例|影像觀察|如何驗證可能原因|
|---|---|---|
|[C18 ACT](contact_sheets/C18_detail.jpg)|約 0.59 秒藍塊隨夾爪升高，0.71 秒已分離下落。成功例 [C20](contact_sheets/C20.jpg) 持續帶往層架。|查物體高度、指距及接觸是否中斷|
|[C35 SmolVLA](contact_sheets/C35_detail.jpg)|約 0.81 秒靠近綠塊，1.14 秒指尖已空手上移，綠塊仍在紅盒。對照 [C39](contact_sheets/C39.jpg)。|核對閉合時的相對位姿|
|[C41 ACT](contact_sheets/C41_detail.jpg)|約 0.56 秒帶動門板，0.88 秒指尖離開，後續門板停住。對照 [C46](contact_sheets/C46.jpg)。|查看門角及成功判定閾值|
|[C56 SmolVLA](contact_sheets/C56_detail.jpg)|約 1.25–1.85 秒環件斜抵紅柱，後續落於柱旁。對照 [C61](contact_sheets/C61.jpg)。|核對孔心、柱心與傾角|

## 人工複核清單

- [C04](contact_sheets/C04_detail.jpg)、[C10](contact_sheets/C10_detail.jpg)、[C12](contact_sheets/C12_detail.jpg) 的錘頭只有小幅位移，約 0.31–0.73 秒需區分拖移或短暫離桌。
- [C16](contact_sheets/C16_detail.jpg)、[C25](contact_sheets/C25_detail.jpg) 的藍塊被指尖遮擋，約 0.43–0.68 秒需確認是否曾抬升。
- [C31](contact_sheets/C31_detail.jpg) 約 4.13–6.24 秒已搬運綠塊，但無法從遮擋畫面判定最後放置狀態。
- [C57](contact_sheets/C57_detail.jpg) 約 1.19–2.00 秒環孔與紅柱在投影上重疊，缺少套入深度資訊。

## 重現

在專案根目錄使用 OpenCV、NumPy、Matplotlib。第一步需要原始影片和 Drive 索引，第二步套用本次逐案視覺註記並輸出細節圖，第三步製圖。樣本檔雜湊若改變，程式會中止套用舊註記。請勿以自動化重跑替代新樣本的視覺判讀。

```powershell
.venv/Scripts/python.exe -B analysis/failure_analysis/extract_frames.py
.venv/Scripts/python.exe -B analysis/failure_analysis/review_cases.py
.venv/Scripts/python.exe -B analysis/failure_analysis/plot_failures.py
```
