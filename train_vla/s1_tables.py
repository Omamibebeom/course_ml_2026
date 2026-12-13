# S1：把 R 階段（原本的 n_action_steps）和 S1（縮短後）同一批 N=50 checkpoint 的評估並排，印出 markdown 表給 S1_action_steps.md
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s1_tables.py
# 資料：R 用 course_ml/results/eval_raw/<model>_n50_s<seed>.json，S1 用 course_ml/results/eval_raw_s1/<label>_n50_s<seed>.json
#   兩者評估都用 --seed=1000，所以第 k 集的起始位置相同，可以逐集配對
import csv
import json
import os

TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
AFFECTED = ["reach-v3", "drawer-open-v3", "box-close-v3", "pick-place-v3", "assembly-v3"]  # S0：第 0 幀物體位置偏移的任務
SEEDS = [1000, 1001, 1002]
MODELS = [("smolvla", "smolvla_nas10", 50, 10), ("act", "act_nas25", 100, 25)]  # (R 的名稱, S1 的名稱, 原本步數, S1 步數)
NEVER = {"drawer-open-v3": [4, 6, 9, 11, 13, 15, 20], "reach-v3": [1, 2, 5, 7, 9, 11, 12, 15, 17]}  # S0：18 個設定都沒成功的位置

# success[(名稱, seed)][task] = 20 個 True/False
success = {}
eval_s = {}
for r_name, s1_name, nas_r, nas_s1 in MODELS:
    for seed in SEEDS:
        for name, path in [(r_name, f"course_ml/results/eval_raw/{r_name}_n50_s{seed}.json"),
                           (s1_name, f"course_ml/results/eval_raw_s1/{s1_name}_n50_s{seed}.json")]:
            if not os.path.exists(path):
                continue
            info = json.load(open(path))
            success[(name, seed)] = {t["task_group"]: t["metrics"]["successes"] for t in info["per_task"]}
            eval_s[(name, seed)] = info["overall"]["eval_s"]

done = [(s1_name, seed) for r_name, s1_name, a, b in MODELS for seed in SEEDS if (s1_name, seed) in success]
print("S1 evaluations available:", done)
print()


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
print("| 模型 | 訓練 seed | 原本（R） | 縮短後（S1） | 差（百分點） |")
print("|---|---|---|---|---|")
for r_name, s1_name, nas_r, nas_s1 in MODELS:
    seeds = [seed for seed in SEEDS if (s1_name, seed) in success]
    for seed in seeds:
        a, n = total(r_name, [seed], TASKS)
        b, n = total(s1_name, [seed], TASKS)
        print(f"| {r_name} {nas_r} → {nas_s1} | {seed} | {100 * a / n:.1f}%（{a}/{n}） | {100 * b / n:.1f}%（{b}/{n}） | {100 * (b - a) / n:+.1f} |")
    if seeds:
        a, n = total(r_name, seeds, TASKS)
        b, n = total(s1_name, seeds, TASKS)
        print(f"| {r_name} {nas_r} → {nas_s1} | 合計 | {100 * a / n:.1f}%（{a}/{n}） | {100 * b / n:.1f}%（{b}/{n}） | {100 * (b - a) / n:+.1f} |")
print()

# 表 2：各任務（已完成的 seed 加總）
header = "| 任務 | 第 0 幀偏移 |"
line = "|---|---|"
for r_name, s1_name, nas_r, nas_s1 in MODELS:
    header += f" {r_name} {nas_r} | {s1_name} | 差 |"
    line += "---|---|---|"
print(header)
print(line)
for task in TASKS:
    text = f"| {task} | {'有' if task in AFFECTED else '無'} |"
    for r_name, s1_name, nas_r, nas_s1 in MODELS:
        seeds = [seed for seed in SEEDS if (s1_name, seed) in success]
        if not seeds:
            text += " − | − | − |"
            continue
        a, n = total(r_name, seeds, [task])
        b, n = total(s1_name, seeds, [task])
        text += f" {a}/{n} | {b}/{n} | {b - a:+d} |"
    print(text)
for group_name, group in [("受影響的 5 個任務", AFFECTED), ("不受影響的 5 個任務", [t for t in TASKS if t not in AFFECTED])]:
    text = f"| **{group_name}** | |"
    for r_name, s1_name, nas_r, nas_s1 in MODELS:
        seeds = [seed for seed in SEEDS if (s1_name, seed) in success]
        if not seeds:
            text += " − | − | − |"
            continue
        a, n = total(r_name, seeds, group)
        b, n = total(s1_name, seeds, group)
        text += f" {a}/{n} | {b}/{n} | {b - a:+d} |"
    print(text)
print()

# 表 3：逐集配對（同一個 checkpoint、同一集）：失敗 → 成功、成功 → 失敗各幾集
print("| 模型 | 任務範圍 | 失敗 → 成功 | 成功 → 失敗 | 兩次都成功 | 兩次都失敗 |")
print("|---|---|---|---|---|---|")
for r_name, s1_name, nas_r, nas_s1 in MODELS:
    seeds = [seed for seed in SEEDS if (s1_name, seed) in success]
    for group_name, group in [("全部 10 個", TASKS), ("受影響的 5 個", AFFECTED), ("不受影響的 5 個", [t for t in TASKS if t not in AFFECTED])]:
        counts = [0, 0, 0, 0]
        for seed in seeds:
            for task in group:
                for a, b in zip(success[(r_name, seed)][task], success[(s1_name, seed)][task]):
                    if not a and b:
                        counts[0] += 1
                    elif a and not b:
                        counts[1] += 1
                    elif a and b:
                        counts[2] += 1
                    else:
                        counts[3] += 1
        if seeds:
            print(f"| {r_name} {nas_r} → {nas_s1} | {group_name} | {counts[0]} | {counts[1]} | {counts[2]} | {counts[3]} |")
print()

# 表 4：drawer-open 與 reach 的 20 個位置（R 的 N=50 與 S1 各 3 個 seed）
shift = {}
for row in csv.DictReader(open("course_ml/results/S0_positions.csv")):
    shift[(row["task"], int(row["episode"]))] = (float(row["shift_step0"]), int(row["n_success_of_18"]))
for task in ["drawer-open-v3", "reach-v3"]:
    print(f"{task}（每格是 3 個 seed 中成功幾個；粗體 = R 階段 18 個設定都沒成功的位置）")
    print()
    print("| 集 | 第 0 幀偏移 (m) | R 18 個設定 | smolvla 50 | smolvla_nas10 | act 100 | act_nas25 |")
    print("|---|---|---|---|---|---|---|")
    for k in range(1, 21):
        mark = f"**{k}**" if k in NEVER[task] else str(k)
        text = f"| {mark} | {shift[(task, k)][0]:.3f} | {shift[(task, k)][1]}/18 |"
        for r_name, s1_name, nas_r, nas_s1 in MODELS:
            seeds = [seed for seed in SEEDS if (s1_name, seed) in success]
            a = sum(success[(r_name, seed)][task][k - 1] for seed in seeds)
            b = sum(success[(s1_name, seed)][task][k - 1] for seed in seeds)
            text += f" {a}/{len(seeds)} | {b}/{len(seeds)} |"
        print(text)
    print()

# 表 5：評估時間（lerobot-eval 自己量的 eval_s，和 date +%s 的牆上時間）
print("| 設定 | 訓練 seed | R：eval_s | R：牆上時間 | S1：eval_s | S1：牆上時間 | S1 開始時 GPU 已用 (MiB) |")
print("|---|---|---|---|---|---|---|")
for r_name, s1_name, nas_r, nas_s1 in MODELS:
    for seed in SEEDS:
        if (s1_name, seed) not in success:
            continue
        r_time = open(f"course_ml/outputs/r/{r_name}_n50_s{seed}/eval_time.txt").read().split()
        s_time = open(f"course_ml/outputs/s1/{s1_name}_n50_s{seed}/eval_time.txt").read().split()
        base = open(f"course_ml/outputs/s1/{s1_name}_n50_s{seed}/eval_baseline.txt").readline().split(",")[0]
        r_wall = int(r_time[1]) - int(r_time[0])
        s_wall = int(s_time[1]) - int(s_time[0])
        print(f"| {r_name} {nas_r} → {nas_s1} | {seed} | {eval_s[(r_name, seed)]:.0f} s | {r_wall // 60}:{r_wall % 60:02d} | "
              f"{eval_s[(s1_name, seed)]:.0f} s | {s_wall // 60}:{s_wall % 60:02d} | {base} |")
