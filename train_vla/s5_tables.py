# S5：把 R（原設定）、S1（縮短 n_action_steps）、S5（原設定 + 修正第 0 幀）同一批 N=50 checkpoint 的評估並排，印出 markdown 表給 S5_frame0_fix.md
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s5_tables.py
# 資料：R 用 results/eval_raw/，S1 用 results/eval_raw_s1/，S5 用 results/eval_raw_s5/
#   三者評估都用 --seed=1000，所以第 k 集的起始位置相同，可以逐集配對
import csv
import json

TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
AFFECTED = ["reach-v3", "drawer-open-v3", "box-close-v3", "pick-place-v3", "assembly-v3"]  # S0：第 0 幀物體位置偏移的任務
UNAFFECTED = [t for t in TASKS if t not in AFFECTED]  # 列表推導：TASKS 裡不在 AFFECTED 的任務
SEEDS = [1000, 1001, 1002]
MODELS = [("act", "act_nas25", "act_f0fix", 100, 25), ("smolvla", "smolvla_nas10", "smolvla_f0fix", 50, 10)]  # (R, S1, S5 的名稱, 原本步數, S1 步數)
NEVER = {"drawer-open-v3": [4, 6, 9, 11, 13, 15, 20], "reach-v3": [1, 2, 5, 7, 9, 11, 12, 15, 17]}  # S0：R 階段 18 個設定都沒成功的位置

# success[(名稱, seed)][task] = 20 個 True/False
success = {}
eval_s = {}
for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
    for seed in SEEDS:
        for name, folder in [(r_name, "eval_raw"), (s1_name, "eval_raw_s1"), (s5_name, "eval_raw_s5")]:
            info = json.load(open(f"course_ml/results/{folder}/{name}_n50_s{seed}.json"))
            success[(name, seed)] = {t["task_group"]: t["metrics"]["successes"] for t in info["per_task"]}  # 字典推導：任務名 → 20 集成功與否
            eval_s[(name, seed)] = info["overall"]["eval_s"]


def total(name, seeds, tasks):
    # 指定的 seed 與任務加總的成功集數與集數
    n = 0
    k = 0
    for seed in seeds:
        for task in tasks:
            n += sum(success[(name, seed)][task])
            k += len(success[(name, seed)][task])
    return n, k


# 表 1：每個 checkpoint 的整體成功率
print("| 模型 | 訓練 seed | R（原設定） | S1（縮短每段步數） | S5（原設定 + 修正第 0 幀） | S5 − R | S5 − S1 |")
print("|---|---|---|---|---|---|---|")
for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
    for seeds, label in [([1000], "1000"), ([1001], "1001"), ([1002], "1002"), (SEEDS, "合計")]:
        a, n = total(r_name, seeds, TASKS)
        b, n = total(s1_name, seeds, TASKS)
        c, n = total(s5_name, seeds, TASKS)
        print(f"| {r_name} | {label} | {100 * a / n:.1f}%（{a}/{n}） | {100 * b / n:.1f}%（{b}/{n}） | "
              f"{100 * c / n:.1f}%（{c}/{n}） | {100 * (c - a) / n:+.1f} | {100 * (c - b) / n:+.1f} |")
print()

# 表 2：各任務（3 個 seed 加總，每格 60 集）
header = "| 任務 | 第 0 幀偏移 |"
line = "|---|---|"
for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
    header += f" {r_name} R | {r_name} S1 | {r_name} S5 |"
    line += "---|---|---|"
print(header)
print(line)
for task in TASKS:
    text = f"| {task} | {'有' if task in AFFECTED else '無'} |"
    for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
        for name in [r_name, s1_name, s5_name]:
            a, n = total(name, SEEDS, [task])
            text += f" {a} |"
    print(text)
for group_name, group in [("受影響的 5 個任務（/300）", AFFECTED), ("不受影響的 5 個任務（/300）", UNAFFECTED)]:
    text = f"| **{group_name}** | |"
    for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
        for name in [r_name, s1_name, s5_name]:
            a, n = total(name, SEEDS, group)
            text += f" **{a}** |"
    print(text)
print()

# 表 3：R → S5 逐集配對（同一個 checkpoint、同一集）
print("| 模型 | 任務範圍 | 失敗 → 成功 | 成功 → 失敗 | 兩次都成功 | 兩次都失敗 | 翻轉合計 |")
print("|---|---|---|---|---|---|---|")
for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
    for group_name, group in [("受影響的 5 個", AFFECTED), ("不受影響的 5 個", UNAFFECTED)]:
        counts = [0, 0, 0, 0]
        for seed in SEEDS:
            for task in group:
                for a, b in zip(success[(r_name, seed)][task], success[(s5_name, seed)][task]):  # zip：同一集的 R 與 S5 結果成對取出
                    if not a and b:
                        counts[0] += 1
                    elif a and not b:
                        counts[1] += 1
                    elif a and b:
                        counts[2] += 1
                    else:
                        counts[3] += 1
        print(f"| {r_name} | {group_name} | {counts[0]} | {counts[1]} | {counts[2]} | {counts[3]} | {counts[0] + counts[1]} |")
print()

# 表 4：R 失敗的集，S1 與 S5 各救回哪些（看兩種改法救的是不是同一批）
print("| 模型 | 任務範圍 | R 失敗的集數 | 只有 S1 成功 | 只有 S5 成功 | S1、S5 都成功 | S1、S5 都失敗 |")
print("|---|---|---|---|---|---|---|")
for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
    for group_name, group in [("受影響的 5 個", AFFECTED), ("不受影響的 5 個", UNAFFECTED)]:
        counts = [0, 0, 0, 0]
        for seed in SEEDS:
            for task in group:
                for k in range(20):
                    if success[(r_name, seed)][task][k]:
                        continue
                    s1 = success[(s1_name, seed)][task][k]
                    s5 = success[(s5_name, seed)][task][k]
                    if s1 and not s5:
                        counts[0] += 1
                    elif s5 and not s1:
                        counts[1] += 1
                    elif s1 and s5:
                        counts[2] += 1
                    else:
                        counts[3] += 1
        print(f"| {r_name} | {group_name} | {sum(counts)} | {counts[0]} | {counts[1]} | {counts[2]} | {counts[3]} |")
print()

# 表 5：drawer-open 與 reach 的 20 個位置（每格是 3 個 seed 中成功幾個）
shift = {}
for row in csv.DictReader(open("course_ml/results/S0_positions.csv")):
    shift[(row["task"], int(row["episode"]))] = (float(row["shift_step0"]), int(row["n_success_of_18"]))
for task in ["drawer-open-v3", "reach-v3"]:
    print(f"{task}（每格是 3 個 seed 中成功幾個；粗體 = R 階段 18 個設定都沒成功的位置）")
    print()
    print("| 集 | 第 0 幀偏移 (m) | R 18 個設定 | act R | act S1 | act S5 | smolvla R | smolvla S1 | smolvla S5 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in range(1, 21):
        mark = f"**{k}**" if k in NEVER[task] else str(k)
        text = f"| {mark} | {shift[(task, k)][0]:.3f} | {shift[(task, k)][1]}/18 |"
        for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
            for name in [r_name, s1_name, s5_name]:
                a = sum(success[(name, seed)][task][k - 1] for seed in SEEDS)  # 3 個 seed 在第 k 集成功的次數
                text += f" {a}/3 |"
        print(text)
    print()

# 表 6：S5 的評估時間與 GPU（整張卡的用量，含另一個視窗的程式）
print("| 設定 | 開始 | lerobot-eval 的 eval_s | 牆上時間 | 開始時 GPU 已用 (MiB) / 使用率 | 評估期間 GPU 峰值 (MiB) | nvidia-smi 取樣數 |")
print("|---|---|---|---|---|---|---|")
for seed in SEEDS:
    for r_name, s1_name, s5_name, nas_r, nas_s1 in MODELS:
        folder = f"course_ml/outputs/s5/{s5_name}_n50_s{seed}"
        times = open(f"{folder}/eval_time.txt").read().split()
        base = open(f"{folder}/eval_baseline.txt").readline().split(",")
        peak = 0
        n = 0
        start = ""
        for row in open(f"{folder}/eval_nvsmi.csv"):
            parts = row.split(",")
            if len(parts) < 3:
                continue
            if start == "":
                start = parts[0].split()[1][:8]
            n += 1
            peak = max(peak, int(parts[1]))
        wall = int(times[1]) - int(times[0])
        print(f"| {s5_name}_n50_s{seed} | {start} | {eval_s[(s5_name, seed)]:.0f} s | {wall // 60}:{wall % 60:02d} | "
              f"{base[0].strip()} / {base[1].strip()}% | {peak} | {n} |")
