# 把 results/ 裡每個工作的 train.json、eval.json、steps、status 整理成 results/summary.csv 與 results/summary.md，
# 再對同一個（資料集, 模型, N）的不同 seed 算離線驗證誤差的平均與標準差
# 用法：python collect.py
import csv
import glob
import json
import os
import statistics

here = os.path.dirname(os.path.abspath(__file__))
rows = []
for status_path in sorted(glob.glob(here + "/results/*.status")):
    name = os.path.basename(status_path)[:-len(".status")]
    parts = name.split("_")
    if name.startswith("smoke_"):
        row = {"name": name, "data": parts[1], "policy": parts[2], "n": 10, "seed": 1000}
    else:
        row = {"name": name, "data": parts[0], "policy": parts[1], "n": int(parts[2][1:]), "seed": int(parts[3][1:])}
    row["status"] = open(status_path).read().strip()
    steps_path = here + f"/results/{name}.steps"
    if os.path.exists(steps_path):
        row["steps"] = open(steps_path).read().strip()
    for kind in ["train", "eval", "eval26"]:
        path = here + f"/results/{name}.{kind}.json"
        if os.path.exists(path) and os.path.getsize(path) > 0:
            try:
                for key, value in json.load(open(path)).items():
                    if not isinstance(value, (list, dict)):
                        row[kind + "_" + key] = value
            except json.JSONDecodeError:
                pass
    rows.append(row)

keys = []
for row in rows:
    for key in row:
        if key not in keys:
            keys.append(key)
with open(here + "/results/summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)


def fmt(value, digits=3):
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return "" if value is None else str(value)


lines = ["# 訓練與離線驗證結果（機器 B）", "",
         "nMAE：預測動作和人實際動作的平均絕對誤差 ÷ 資料集動作標準差（沒有單位，越小越好）；只比每段預測的前 10 步", "",
         "驗證集：JetArm 是第 42 集（N=50 只剩這 1 集沒用到）；SO-101 是每個任務的前 10 集（共 50 集）", "",
         "「nMAE 26 集」：JetArm N=10/25 的模型另外在 N=25 沒用到的 26 集上驗證（每 4 幀取 1 幀，約 990 個樣本），比只用 1 集可靠", "",
         "| 名稱 | 狀態 | 步數 | steps/s | 訓練分鐘 | 峰值 reserved GiB | loss 第一筆→最後 | nMAE 全部 | nMAE 手臂 | nMAE 夾爪 | 驗證樣本 | nMAE 26 集 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for row in rows:
    lines.append("| " + " | ".join([
        row["name"], row["status"], fmt(row.get("steps")), fmt(row.get("train_steps_per_s"), 2), fmt(row.get("train_train_minutes"), 0),
        fmt(row.get("train_max_memory_reserved_GiB"), 2),
        fmt(row.get("train_loss_first")) + " → " + fmt(row.get("train_loss_last")),
        fmt(row.get("eval_nmae_all")), fmt(row.get("eval_nmae_arm")), fmt(row.get("eval_nmae_gripper")), fmt(row.get("eval_n_samples")),
        fmt(row.get("eval26_nmae_all")),
    ]) + " |")


def grouped(key):
    groups = {}
    for row in rows:
        if row["name"].startswith("smoke_") or key not in row:
            continue
        groups.setdefault((row["data"], row["policy"], row["n"]), []).append(row[key])
    return groups


def cell(values):
    if not values:
        return ""
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.3f} ± {std:.3f} ({len(values)})"


for key, title, ns in [("eval_nmae_all", "原本的驗證集", [10, 25, 50]), ("eval26_nmae_all", "JetArm 26 集驗證", [10, 25])]:
    groups = grouped(key)
    if not groups:
        continue
    lines += ["", f"## 資料量曲線：{title}（nMAE 全部，平均 ± 標準差（seed 數））", "",
              "| 資料集 | 模型 | " + " | ".join(f"N={n}" for n in ns) + " |", "|---|---|" + "---|" * len(ns)]
    for data, policy in sorted({(d, p) for d, p, _ in groups}):
        lines.append(f"| {data} | {policy} | " + " | ".join(cell(groups.get((data, policy, n), [])) for n in ns) + " |")
open(here + "/results/summary.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
