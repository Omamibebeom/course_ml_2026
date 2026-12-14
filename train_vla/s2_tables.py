# 從 runs.csv、S_configs.csv、R_configs.csv 產生 S2 報告用的 markdown 表格：smolvla_noexpert 和 R 的 SmolVLA 比（課程專題支線）
# 用法：python course_ml/train_vla/s2_tables.py（原評估，runs.csv）；加 f0fix 改用第 0 幀修正後的重評（S5_runs.csv，另一個視窗產生）
import csv
import statistics
import sys

seeds = ["1000", "1001", "1002"]
ns = ["10", "50"]
models = ["smolvla", "smolvla_noexpert"]
tasks = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
# 受第 0 幀錯誤影響的 5 個任務（S5_frame0_fix.md 第 4 節）
frame0_tasks = ["reach-v3", "drawer-open-v3", "box-close-v3", "pick-place-v3", "assembly-v3"]

path = "course_ml/results/runs.csv"
label = ""
if len(sys.argv) > 1 and sys.argv[1] == "f0fix":
    path = "course_ml/results/S5_runs.csv"
    label = "；第 0 幀修正後"

# 各「模型 × N × seed × 任務」的成功集數與集數；S5_runs.csv 的 model 欄多 _f0fix，去掉後和 runs.csv 同名
n_success = {}
n_episodes = {}
for row in csv.DictReader(open(path)):
    model = row["model"].replace("_f0fix", "")
    if model in models and row["n_demos"] in ns and row["train_seed"] in seeds:
        key = (model, row["n_demos"], row["train_seed"], row["task"])
        n_success[key] = int(row["n_success"])
        n_episodes[key] = int(row["n_episodes"])

print(f"### 各 seed 的成功率（10 個任務合計，每格 200 集{label}）")
print()
print("| N | 訓練 seed | R：SmolVLA（動作頭有預訓練） | S2：smolvla_noexpert | 差（S2 − R，百分點） |")
print("|---|---|---|---|---|")
for n in ns:
    rates = {"smolvla": [], "smolvla_noexpert": []}
    total_s = {"smolvla": 0, "smolvla_noexpert": 0}
    total_e = {"smolvla": 0, "smolvla_noexpert": 0}
    for seed in seeds:
        line = f"| {n} | {seed} |"
        for model in models:
            s = 0
            e = 0
            for task in tasks:
                s = s + n_success[(model, n, seed, task)]
                e = e + n_episodes[(model, n, seed, task)]
            rates[model].append(100 * s / e)
            total_s[model] = total_s[model] + s
            total_e[model] = total_e[model] + e
            line = line + f" {100 * s / e:.1f}%（{s}/{e}） |"
        line = line + f" {rates['smolvla_noexpert'][-1] - rates['smolvla'][-1]:+.1f} |"
        print(line)
    line = f"| {n} | 平均 ± 標準差 |"
    for model in models:
        # statistics.stdev 用 n − 1 算，和 R_all_seeds.md 的表 2 相同
        line = line + f" {statistics.mean(rates[model]):.1f} ± {statistics.stdev(rates[model]):.1f} |"
    line = line + f" {statistics.mean(rates['smolvla_noexpert']) - statistics.mean(rates['smolvla']):+.1f} |"
    print(line)
    line = f"| {n} | 三個 seed 加總 |"
    for model in models:
        line = line + f" {100 * total_s[model] / total_e[model]:.1f}%（{total_s[model]}/{total_e[model]}） |"
    diff = 100 * total_s["smolvla_noexpert"] / total_e["smolvla_noexpert"] - 100 * total_s["smolvla"] / total_e["smolvla"]
    print(line + f" {diff:+.1f} |")
print()

# 各「模型 × N × seed × 分組」的成功集數
group_s = {}
for key in n_success:
    # key 是 (模型, N, seed, 任務) 四個值
    model, n, seed, task = key
    group = "不受影響"
    if task in frame0_tasks:
        group = "受影響"
    group_key = (model, n, seed, group)
    group_s[group_key] = group_s.get(group_key, 0) + n_success[key]

print(f"### 受第 0 幀影響／不受影響的 5 個任務（成功集數；每格 100 集，加總列 300 集{label}）")
print()
print("| N | 訓練 seed | 受影響：R | 受影響：S2 | 差 | 不受影響：R | 不受影響：S2 | 差 |")
print("|---|---|---|---|---|---|---|---|")
for n in ns:
    for seed in seeds:
        line = f"| {n} | {seed} |"
        for group in ["受影響", "不受影響"]:
            r = group_s[("smolvla", n, seed, group)]
            s2 = group_s[("smolvla_noexpert", n, seed, group)]
            line = line + f" {r} | {s2} | {s2 - r:+d} |"
        print(line)
    line = f"| {n} | 三個 seed 加總 |"
    for group in ["受影響", "不受影響"]:
        r = 0
        s2 = 0
        for seed in seeds:
            r = r + group_s[("smolvla", n, seed, group)]
            s2 = s2 + group_s[("smolvla_noexpert", n, seed, group)]
        line = line + f" {r} | {s2} | {s2 - r:+d} |"
    print(line)
print()

print(f"### 各任務成功率（成功集數／集數，三個 seed 加總；＊ 是受第 0 幀影響的任務{label}）")
print()
print("| 任務 | R N=10 | S2 N=10 | 差 | R N=50 | S2 N=50 | 差 |")
print("|---|---|---|---|---|---|---|")
for task in tasks:
    line = "| " + task + " |"
    if task in frame0_tasks:
        line = "| " + task + " ＊ |"
    for n in ns:
        counts = []
        for model in models:
            s = 0
            e = 0
            for seed in seeds:
                s = s + n_success[(model, n, seed, task)]
                e = e + n_episodes[(model, n, seed, task)]
            counts.append(s)
            line = line + f" {s}/{e} |"
        line = line + f" {counts[1] - counts[0]:+d} |"
    print(line)
print()

# 修正後只印成功率的三個表；時間與 loss 和修正前相同
if label != "":
    sys.exit()

# R 同 N、同 seed 的 loss，key 是 R 的設定名稱
r_loss = {}
for row in csv.DictReader(open("course_ml/results/R_configs.csv")):
    r_loss[row["config"]] = row["loss_100"] + " → " + row["loss_last"]

print("### 每個設定的時間與訓練數字")
print()
print("| 設定 | 步數 | steps/s | 訓練 | 評估 | 合計 | max_memory_reserved (GiB) | nvidia-smi 峰值／開始前 (MiB) | loss@100 → 最後 | R 同 N、同 seed 的 loss@100 → 最後 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for row in csv.DictReader(open("course_ml/results/S_configs.csv")):
    if row["stage"] == "S2" and row["status"] == "完成":
        train_s = int(float(row["train_time_s"]))
        eval_s = int(float(row["eval_time_s"]))
        times = []
        for t in [train_s, eval_s, train_s + eval_s]:
            # 秒換成 h:mm
            times.append(f"{t // 3600}:{t % 3600 // 60:02d}")
        r_config = "smolvla_n" + row["n_demos"] + "_s" + row["train_seed"]
        print(f"| {row['config']} | {row['steps']} | {row['steps_per_s']} | {times[0]} | {times[1]} | {times[2]} | "
              f"{row['max_memory_reserved_gib']} | {row['nvsmi_peak_mib']}／{row['nvsmi_baseline_mib']} | "
              f"{row['loss_100']} → {row['loss_last']} | {r_loss[r_config]} |")
