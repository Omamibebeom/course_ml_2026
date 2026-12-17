# 成員 C 進度｜2026-12-16

**完成**　以 S5 原始紀錄核對 570 筆任務彙總，完成 [統計與區間估計](statistical_analysis.md)、[11 張圖及解讀](figure_analysis.md) 與 [8 份表格](tables/)。[分析](compute_metrics.py) 和 [繪圖](plot_results.py) 程式可按 [README](README.md) 重跑。原有三篇文獻筆記與雙語草稿保持不變。

**發現**　[正式主表](tables/model.csv) 顯示每任務 10 條示範時三個影像策略相差最多 1.33 個百分點。ACT 使用 ImageNet 骨幹，增加至 50 條時達 82%。多任務 MLP 為 79.17%，差距主要來自 assembly。三種子 t 區間僅供探索，目標座標消融另提供固定模型的位置配對區間。

**請 A 協助**　若有當時 LeRobot 評估器版本的回合排序原始碼或逐集 reset_seed 對照，請提供，方便確認影像結果是否可配對。

**請 B 協助**　如有 S5 多任務 MLP 的實測訓練時間，請提供記錄。Fig11 目前僅列其架構推算參數量。

**失敗案例**　[中英文報告與 Fig12–14](failure_analysis/failure_analysis.md) 已完成。1,600 支影片皆配對。檢視 S5、N=50 的 ACT 29 支及 SmolVLA 33 支，其中 20 支成功對照、35 支失敗可判讀、7 支待複核。抓取失敗占已判讀失敗 15/35，僅限本次樣本。X-VLA 缺影片。

**審查與重現**　第一次獨立審查核對 16,800 次影像評估、8,400 筆狀態紀錄及 58 筆文獻數值。本次核對 [1,600 筆影片索引](failure_analysis/video_inventory.csv) 與原始 JSON 一致，固定 seed 42 重現 [62 筆抽樣](failure_analysis/sample.csv)，[192 筆分類統計](failure_analysis/failure_case_summary.csv) 的件數及比例均一致。42 支失敗中 35 支可分類、7 支待人工確認。這些檢查未驗證所有回合的 reset seed，仍無法進行影像跨模型配對 bootstrap。

**版本**　C 的圖表使用基底 98f3452。main 的 9ad720d 已補 B 的 S5 單任務架構實驗，Fig10 仍是原本的 Pre-fix 對照。

**待辦**　請組員協助核對 C04、C10、C12、C16、C25、C31、C57 的物體高度或最終位姿。如能取得逐集終止旗標，再核實 timeout。整合報告與簡報。Fig10 僅供舊版消融附錄，Fig08 為單一種子。
