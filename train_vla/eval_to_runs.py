# R4：把一次 lerobot-eval 的 eval_info.json 轉成 course_ml/results/runs.csv 的列（一列 = 模型 × N × seed × 任務）
# 用法：python course_ml/train_vla/eval_to_runs.py <eval_info.json> <model> <n_demos> <train_seed> [note]
# 同一組 (model, n_demos, train_seed) 已經有列時先刪掉再寫，所以重跑不會重複；date 是 eval_info.json 寫出的日期
# S3 同一個設定有多個 checkpoint：note 以 steps=<步數> 開頭時，步數也算進「同一組」的判斷，不同 checkpoint 的列分開保留
import csv
import datetime
import json
import os
import sys

info_path, model, n_demos, train_seed = sys.argv[1:5]
note = ""
if len(sys.argv) > 5:
    note = sys.argv[5]
runs_path = "course_ml/results/runs.csv"
columns = ["model", "n_demos", "train_seed", "task", "n_success", "n_episodes", "who", "date", "note"]



def steps_tag(text):
    # note 的第一個字是 steps=<步數> 時回傳它，否則回傳空字串
    first = text.split(" ")[0]
    if first.startswith("steps="):
        return first
    return ""


rows = []
if os.path.exists(runs_path):
    for row in csv.DictReader(open(runs_path)):
        if not (row["model"] == model and row["n_demos"] == n_demos and row["train_seed"] == train_seed
                and steps_tag(row["note"]) == steps_tag(note)):
            rows.append(row)

info = json.load(open(info_path))
date = datetime.date.fromtimestamp(os.path.getmtime(info_path)).isoformat()
for task in info["per_task"]:
    rows.append({"model": model, "n_demos": n_demos, "train_seed": train_seed, "task": task["task_group"],
                 "n_success": task["n_success"], "n_episodes": task["n_episodes"],
                 "who": "A", "date": date, "note": note})

with open(runs_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
print("rows written for", model, n_demos, train_seed, ":", len(info["per_task"]), "| total rows:", len(rows))
