# 從 runs.csv 與 R_configs.csv 產生 R 階段報告用的 markdown 表格（課程專題支線）
# 用法：python course_ml/train_vla/r_tables.py 1000             只看 seed 1000
#       python course_ml/train_vla/r_tables.py 1000 1001 1002  多個 seed：成功集數加總後算成功率
import csv
import sys

seeds = sys.argv[1:]
models = ["smolvla", "act"]
model_names = {"smolvla": "SmolVLA", "act": "ACT"}
ns = ["10", "25", "50"]
tasks = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]

# 各「模型 × N × 任務」的成功集數與集數，多個 seed 加總
n_success = {}
n_episodes = {}
for row in csv.DictReader(open("course_ml/results/runs.csv")):
    if row["train_seed"] in seeds:
        key = (row["model"], row["n_demos"], row["task"])
        n_success[key] = n_success.get(key, 0) + int(row["n_success"])
        n_episodes[key] = n_episodes.get(key, 0) + int(row["n_episodes"])

print("### 模型 × N：10 個任務合計的成功率")
print()
print("| 模型 | N=10 | N=25 | N=50 |")
print("|---|---|---|---|")
for model in models:
    line = "| " + model_names[model] + " |"
    for n in ns:
        s = 0
        e = 0
        for task in tasks:
            s = s + n_success.get((model, n, task), 0)
            e = e + n_episodes.get((model, n, task), 0)
        if e == 0:
            line = line + " – |"
        else:
            line = line + f" {100 * s / e:.1f}%（{s}/{e}） |"
    print(line)
print()

print("### 各任務成功率（成功集數／集數）")
print()
header = "| 任務 |"
for model in models:
    for n in ns:
        header = header + " " + model_names[model] + " N=" + n + " |"
print(header)
print("|---" * (len(models) * len(ns) + 1) + "|")
for task in tasks:
    line = "| " + task + " |"
    for model in models:
        for n in ns:
            key = (model, n, task)
            if key in n_success:
                line = line + f" {n_success[key]}/{n_episodes[key]} |"
            else:
                line = line + " – |"
    print(line)
print()

print("### 每個設定的時間與訓練數字")
print()
print("| 設定 | 步數 | steps/s | 訓練 | 評估 | 合計 | max_memory_reserved (GiB) | nvidia-smi 峰值 (MiB) | loss@100 → 最後 | 備註 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for row in csv.DictReader(open("course_ml/results/R_configs.csv")):
    if row["train_seed"] in seeds and row["status"] == "完成":
        train_s = int(float(row["train_time_s"]))
        eval_s = int(float(row["eval_time_s"]))
        times = []
        for t in [train_s, eval_s, train_s + eval_s]:
            # 秒換成 h:mm
            times.append(f"{t // 3600}:{t % 3600 // 60:02d}")
        print(f"| {row['config']} | {row['steps']} | {row['steps_per_s']} | {times[0]} | {times[1]} | {times[2]} | "
              f"{row['max_memory_reserved_gib']} | {row['nvsmi_peak_mib']} | {row['loss_100']} → {row['loss_last']} | {row['note']} |")
