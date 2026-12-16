大家好，我是 C。S5 統計、Fig01–14、三篇論文比較及失敗案例分析都已整理在 member-c-analysis 分支，請從這裡看 👇
https://github.com/Omamibebeom/course_ml_2026/tree/member-c-analysis/analysis

README.md 是總覽，statistical_analysis.md 有正式主表與 95% 區間，figure_analysis.md 解讀 Fig01–11。literature/ 放文獻與雙語草稿，failure_analysis/ 放 Fig12–14、逐案紀錄和影格證據。

每任務 50 條示範時，ACT 82%、多任務 MLP 79.17%、SmolVLA 60.67%、X-VLA 56.67%。ACT 用 ImageNet 預訓練骨幹，和 MLP 的整體差距主要來自 assembly。簡報推薦 Fig01、09、14。Fig10 是修正前消融，請勿當成 B 新版 S5 結果。

第一次獨立審查已核對原始評估和 58 筆文獻數值。這次也確認 1,600 筆影片索引與原始 JSON 一致、62 筆抽樣可重現、192 筆分類統計一致。42 支失敗中 35 支可分類，7 支待複核。抓取失敗占 15/35，只代表已分類樣本。缺少 X-VLA 影片，跨影像模型配對 bootstrap 仍缺完整 reset seed 證據。

請大家協助看 C04、C10、C12、C16、C25、C31、C57 的細節圖。如果有逐集 seed 對照，也請提供，謝謝！
