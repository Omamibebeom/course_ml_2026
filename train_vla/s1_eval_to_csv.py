# S1：把一次 lerobot-eval 的 eval_info.json 轉成 course_ml/results/S1_runs.csv 的列（欄位同 runs.csv，一列 = 模型 × N × seed × 任務）
# 用法：python course_ml/train_vla/s1_eval_to_csv.py <eval_info.json> <model> <n_demos> <train_seed> [note] [輸出檔，預設 S1_runs.csv]
# S5 也用這支，第 6 個參數給 course_ml/results/S5_runs.csv
# 同一組 (model, n_demos, train_seed, note) 已經有列時先刪掉再寫，所以重跑不會重複；date 是 eval_info.json 的修改日期
# note 也算在內，因為 S3 同一個訓練 run 有好幾個 checkpoint，只靠 note（steps=<步數>）區分
# 不動 runs.csv（runs.csv 由 eval_to_runs.py 寫）
import csv
import datetime
import json
import os
import sys

info_path, model, n_demos, train_seed = sys.argv[1:5]
note = ""
if len(sys.argv) > 5:
    note = sys.argv[5]
out_path = "course_ml/results/S1_runs.csv"
if len(sys.argv) > 6:
    out_path = sys.argv[6]
columns = ["model", "n_demos", "train_seed", "task", "n_success", "n_episodes", "who", "date", "note"]

rows = []
if os.path.exists(out_path):
    for row in csv.DictReader(open(out_path)):
        if not (row["model"] == model and row["n_demos"] == n_demos and row["train_seed"] == train_seed and row["note"] == note):
            rows.append(row)

info = json.load(open(info_path))
date = datetime.date.fromtimestamp(os.path.getmtime(info_path)).isoformat()
for task in info["per_task"]:
    rows.append({"model": model, "n_demos": n_demos, "train_seed": train_seed, "task": task["task_group"],
                 "n_success": task["n_success"], "n_episodes": task["n_episodes"],
                 "who": "A", "date": date, "note": note})

with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
print("rows written for", model, n_demos, train_seed, ":", len(info["per_task"]), "| total rows:", len(rows))
