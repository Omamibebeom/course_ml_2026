# S5 延伸：S2（smolvla_noexpert）、S3（smolvla_long、act_long）、R smolvla N=10 修正第 0 幀前後的評估並排，印出 markdown 表
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s5_tables_s2s3.py
# 修正前：R 用 results/eval_raw/，S2 用 results/eval_raw_s2/，S3 用 outputs/s/<run>/eval_<步數>/eval_info.json（訓練視窗的輸出，只讀）
# 修正後：results/eval_raw_s5/（N=50 的 smolvla、act 是 S5 已經評過的對照）
# 全部評估都用 --seed=1000，同一任務第 k 集的起始位置相同，可以逐集配對
import json
import os

TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
AFFECTED = ["reach-v3", "drawer-open-v3", "box-close-v3", "pick-place-v3", "assembly-v3"]  # S0：第 0 幀物體位置偏移的任務
UNAFFECTED = [t for t in TASKS if t not in AFFECTED]  # 列表推導：TASKS 裡不在 AFFECTED 的任務
SEEDS = [1000, 1001, 1002]
RAW = "course_ml/results"
S = "course_ml/outputs/s"

# 每一列：(顯示名稱, 組別, 修正前的檔案, 修正後的設定名稱)；修正後的檔案是 eval_raw_s5/<設定名稱>.json
PAIRS = []
for n in [10, 50]:
    for seed in SEEDS:
        PAIRS.append((f"smolvla_n{n}_s{seed}", f"smolvla N={n}", f"{RAW}/eval_raw/smolvla_n{n}_s{seed}.json", f"smolvla_f0fix_n{n}_s{seed}"))
        PAIRS.append((f"smolvla_noexpert_n{n}_s{seed}", f"noexpert N={n}", f"{RAW}/eval_raw_s2/smolvla_noexpert_n{n}_s{seed}.json",
                      f"smolvla_noexpert_f0fix_n{n}_s{seed}"))
PAIRS.append(("smolvla_n50_s1000（R，20000 步）", "smolvla R", f"{RAW}/eval_raw/smolvla_n50_s1000.json", "smolvla_f0fix_n50_s1000"))
for step in ["020000", "040000", "060000"]:
    PAIRS.append((f"smolvla_long_n50_s1000 第 {int(step)} 步", "smolvla_long", f"{S}/smolvla_long_n50_s1000/eval_{step}/eval_info.json",
                  f"smolvla_long_f0fix_n50_s1000_{step}"))
PAIRS.append(("act_n50_s1000（R，49000 步）", "act R", f"{RAW}/eval_raw/act_n50_s1000.json", "act_f0fix_n50_s1000"))
for step in ["049000", "098000", "147000"]:
    PAIRS.append((f"act_long_n50_s1000 第 {int(step)} 步", "act_long", f"{S}/act_long_n50_s1000/eval_{step}/eval_info.json",
                  f"act_long_f0fix_n50_s1000_{step}"))

# success[(顯示名稱, "pre" 或 "post")][task] = 20 個 True/False
success = {}
eval_s = {}
done = []
for name, group, pre_path, config in PAIRS:
    post_path = f"{RAW}/eval_raw_s5/{config}.json"
    if not os.path.exists(post_path):  # 佇列還沒跑完的設定跳過
        continue
    done.append((name, group, pre_path, config))
    for when, path in [("pre", pre_path), ("post", post_path)]:
        info = json.load(open(path))
        success[(name, when)] = {t["task_group"]: t["metrics"]["successes"] for t in info["per_task"]}  # 字典推導：任務名 → 20 集成功與否
        eval_s[(name, when)] = info["overall"]["eval_s"]


def count(name, when, tasks):
    # 指定任務加總的成功集數
    n = 0
    for task in tasks:
        n += sum(success[(name, when)][task])
    return n


# 表 1：每個 checkpoint 修正前後的整體成功率（每格 200 集；受影響、不受影響各 100 集）
print("| checkpoint | 修正前 | 修正後 | 差 | 受影響 5 任務 前 → 後（/100） | 不受影響 5 任務 前 → 後（/100） |")
print("|---|---|---|---|---|---|")
for name, group, pre_path, config in done:
    a = count(name, "pre", TASKS)
    b = count(name, "post", TASKS)
    print(f"| {name} | {a / 2:.1f}%（{a}） | {b / 2:.1f}%（{b}） | {(b - a) / 2:+.1f} | "
          f"{count(name, 'pre', AFFECTED)} → {count(name, 'post', AFFECTED)} | {count(name, 'pre', UNAFFECTED)} → {count(name, 'post', UNAFFECTED)} |")
print()

# 表 2：S2 的比較（有 action expert 的 smolvla 對 noexpert），每格是 3 個 seed 加總（600 集）或單一 seed（200 集）
print("| N | 訓練 seed | smolvla 修正前 | noexpert 修正前 | 差 | smolvla 修正後 | noexpert 修正後 | 差 |")
print("|---|---|---|---|---|---|---|---|")
for n in [10, 50]:
    for seeds, label in [([1000], "1000"), ([1001], "1001"), ([1002], "1002"), (SEEDS, "合計")]:
        values = []
        for when in ["pre", "post"]:
            for model in ["smolvla", "smolvla_noexpert"]:
                total = 0
                for seed in seeds:
                    if (f"{model}_n{n}_s{seed}", when) in success:
                        total += count(f"{model}_n{n}_s{seed}", when, TASKS)
                values.append(total)
        k = 200 * len(seeds)
        print(f"| {n} | {label} | {100 * values[0] / k:.1f}% | {100 * values[1] / k:.1f}% | {100 * (values[1] - values[0]) / k:+.1f} | "
              f"{100 * values[2] / k:.1f}% | {100 * values[3] / k:.1f}% | {100 * (values[3] - values[2]) / k:+.1f} |")
print("（表 2 若有 seed 還沒跑完，該 seed 的格子會偏低，以表 1 為準）")
print()

# 表 3：各任務修正後的成功集數，括號是修正前（S2 的組別 3 個 seed 加總 /60；S3 的組別每格 /20）
for title, groups in [("S2 與 R N=10（/60）", ["smolvla N=10", "noexpert N=10", "smolvla N=50", "noexpert N=50"]),
                      ("S3（/20）", ["smolvla R", "smolvla_long", "act R", "act_long"])]:
    # S2 的表一欄是一個組別（3 個 seed 加總）；S3 的表一欄是一個 checkpoint
    if title.startswith("S2"):
        columns = groups
    else:
        columns = [name for name, group, pre_path, config in done if group in groups]  # 列表推導：屬於這幾個組別的 checkpoint
    print(title)
    print()
    print("| 任務 | 第 0 幀偏移 | " + " | ".join(columns) + " |")
    print("|---|---|" + "---|" * len(columns))
    for tasks, label in [([t], t) for t in TASKS] + [(AFFECTED, "**受影響 5 個**"), (UNAFFECTED, "**不受影響 5 個**")]:  # 先逐任務，最後兩列是分組加總
        if len(tasks) == 1:
            text = f"| {label} | {'有' if tasks[0] in AFFECTED else '無'} |"
        else:
            text = f"| {label} | |"
        for column in columns:
            pre = 0
            post = 0
            for name, group, pre_path, config in done:
                if name == column or (group == column and title.startswith("S2")):
                    pre += count(name, "pre", tasks)
                    post += count(name, "post", tasks)
            text += f" {post}（{pre}） |"
        print(text)
    print()

# 表 4：修正前 → 修正後逐集配對；不受影響的任務沒有改到環境，翻轉來自評估本身的隨機性（ACT 推論沒有隨機性，應接近 0）
print("| 組別 | checkpoint 數 | 受影響：失敗 → 成功 | 受影響：成功 → 失敗 | 不受影響：失敗 → 成功 | 不受影響：成功 → 失敗 |")
print("|---|---|---|---|---|---|")
for group_name in ["smolvla N=10", "noexpert N=10", "smolvla N=50", "noexpert N=50", "smolvla_long", "act_long"]:
    counts = [0, 0, 0, 0]
    n_ckpt = 0
    for name, group, pre_path, config in done:
        if group != group_name:
            continue
        n_ckpt += 1
        for i, tasks in [(0, AFFECTED), (2, UNAFFECTED)]:
            for task in tasks:
                for a, b in zip(success[(name, "pre")][task], success[(name, "post")][task]):  # zip：同一集的修正前與修正後成對取出
                    if not a and b:
                        counts[i] += 1
                    if a and not b:
                        counts[i + 1] += 1
    if n_ckpt > 0:
        print(f"| {group_name} | {n_ckpt} | {counts[0]} | {counts[1]} | {counts[2]} | {counts[3]} |")
print()

# 表 5：同一個訓練 seed、同樣步數的兩個 run（R 的 act_n50_s1000 與 act_long 第 49000 步），逐集比較是否相同
if ("act_long_n50_s1000 第 49000 步", "pre") in success:
    for when in ["pre", "post"]:
        n_diff = 0
        for task in TASKS:
            for a, b in zip(success[("act_n50_s1000（R，49000 步）", when)][task], success[("act_long_n50_s1000 第 49000 步", when)][task]):
                if a != b:
                    n_diff += 1
        print(f"act R 49000 步 對 act_long 第 49000 步（{'修正前' if when == 'pre' else '修正後'}）：200 集中結果不同的集數 = {n_diff}")
    print()

# 表 6：這次 15 個評估的時間與 GPU（整張卡的用量，含另一個視窗的程式）
print("| 設定 | 開始 | lerobot-eval 的 eval_s | 牆上時間 | 開始時 GPU 已用 (MiB) / 使用率 | 評估期間 GPU 峰值 (MiB) |")
print("|---|---|---|---|---|---|")
for name, group, pre_path, config in done:
    if group in ["smolvla N=50", "smolvla R", "act R"]:  # S5 已經評過，不是這次跑的
        continue
    folder = f"course_ml/outputs/s5/{config}"
    times = open(f"{folder}/eval_time.txt").read().split()
    base = open(f"{folder}/eval_baseline.txt").readline().split(",")
    peak = 0
    start = ""
    for row in open(f"{folder}/eval_nvsmi.csv"):
        parts = row.split(",")
        if len(parts) < 3:
            continue
        if start == "":
            start = parts[0].split()[1][:8]
        peak = max(peak, int(parts[1]))
    wall = int(times[1]) - int(times[0])
    print(f"| {config} | {start} | {eval_s[(name, 'post')]:.0f} s | {wall // 60}:{wall % 60:02d} | "
          f"{base[0].strip()} / {base[1].strip()}% | {peak} |")
