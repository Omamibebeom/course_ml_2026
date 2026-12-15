# 從評估檔與 S_configs.csv 產生 S4 報告（X-VLA）與 S_summary 第 3 題用的 markdown 表格（課程專題支線）
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s4_tables.py
# 修正前：R 的 ACT、SmolVLA 是 results/eval_raw/<模型>_n<N>_s<seed>.json；X-VLA 是 results/eval_raw_s4/xvla_n<N>_s<seed>.json
# 修正後：results/eval_raw_s5/<模型>_f0fix_n<N>_s<seed>.json（第 0 幀修正後的重評）
# 所有評估都是 10 個任務 × 20 集、--seed=1000，所以同一任務第 k 集的起始位置在每個設定都相同
import csv
import json
import math

tasks = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
# 受第 0 幀錯誤影響的 5 個任務（S5_frame0_fix.md 第 4 節）
frame0_tasks = ["reach-v3", "drawer-open-v3", "box-close-v3", "pick-place-v3", "assembly-v3"]
other_tasks = []
for task in tasks:
    if task not in frame0_tasks:
        other_tasks.append(task)
seeds = [1000, 1001, 1002]
ns = [10, 25, 50]
models = ["act", "smolvla", "xvla"]
names = {"act": "ACT", "smolvla": "SmolVLA", "xvla": "X-VLA"}

# 成功集數與集數，key 是 (前／後, 模型, N, seed, 任務)；前 = 原本的評估，後 = 第 0 幀修正後的重評
n_success = {}
n_episodes = {}
for model in models:
    for n in ns:
        for seed in seeds:
            pre_path = f"course_ml/results/eval_raw/{model}_n{n}_s{seed}.json"
            if model == "xvla":
                pre_path = f"course_ml/results/eval_raw_s4/xvla_n{n}_s{seed}.json"
            post_path = f"course_ml/results/eval_raw_s5/{model}_f0fix_n{n}_s{seed}.json"
            for version, path in [("前", pre_path), ("後", post_path)]:
                for row in json.load(open(path))["per_task"]:
                    key = (version, model, n, seed, row["task_group"])
                    n_success[key] = row["n_success"]
                    n_episodes[key] = row["n_episodes"]


def total(version, model, n, seed_list, task_list):
    # 指定的 seed 與任務加總的成功集數與集數
    s = 0
    e = 0
    for seed in seed_list:
        for task in task_list:
            s = s + n_success[(version, model, n, seed, task)]
            e = e + n_episodes[(version, model, n, seed, task)]
    return s, e


print("### 表 1｜X-VLA 整體成功率（每個 seed 200 集，受影響、不受影響各 100 集；合計是 3 個 seed 共 600 集）")
print()
print("| N | 訓練 seed | 修正前 | 修正後 | 後 − 前（百分點） | 受影響 5 任務：前 → 後 | 不受影響 5 任務：前 → 後 |")
print("|---|---|---|---|---|---|---|")
for n in ns:
    for seed_list in [[1000], [1001], [1002], seeds]:
        label = str(seed_list[0])
        if len(seed_list) == 3:
            label = "合計"
        line = f"| {n} | {label} |"
        rate = {}
        for version in ["前", "後"]:
            s, e = total(version, "xvla", n, seed_list, tasks)
            rate[version] = 100 * s / e
            line = line + f" {rate[version]:.1f}%（{s}/{e}） |"
        line = line + f" {rate['後'] - rate['前']:+.1f} |"
        for task_list in [frame0_tasks, other_tasks]:
            pre, e = total("前", "xvla", n, seed_list, task_list)
            post, e = total("後", "xvla", n, seed_list, task_list)
            line = line + f" {pre} → {post} |"
        print(line)
print()

print("### 表 2｜X-VLA 各任務（3 個 seed 合計的成功集數，每格 60 集；前 → 後；＊ 是受第 0 幀影響的任務）")
print()
print("| 任務 | N=10 | N=25 | N=50 |")
print("|---|---|---|---|")
for task in tasks:
    name = task
    if task in frame0_tasks:
        name = task + " ＊"
    line = "| " + name + " |"
    for n in ns:
        pre, e = total("前", "xvla", n, seeds, [task])
        post, e = total("後", "xvla", n, seeds, [task])
        line = line + f" {pre} → {post} |"
    print(line)
print()

print("### 表 3｜X-VLA 訓練數字（S_configs.csv；和另一個視窗的評估同時跑，時間只記錄、不和 R 比）")
print()
print("| 設定 | 步數 | batch | steps/s | 訓練（h:mm） | 評估（h:mm） | max_memory_reserved (GiB) | max_memory_allocated (GiB) | nvidia-smi 峰值／開始前 (MiB) | loss@100 → 最後 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for row in csv.DictReader(open("course_ml/results/S_configs.csv")):
    if row["stage"] == "S4":
        times = []
        for t in [int(float(row["train_time_s"])), int(float(row["eval_time_s"]))]:
            # 秒換成 h:mm
            times.append(f"{t // 3600}:{t % 3600 // 60:02d}")
        print(f"| {row['config']} | {row['steps']} | {row['batch_size']} | {row['steps_per_s']} | {times[0]} | {times[1]} | "
              f"{row['max_memory_reserved_gib']} | {row['max_memory_allocated_gib']} | "
              f"{row['nvsmi_peak_mib']}／{row['nvsmi_baseline_mib']} | {row['loss_100']} → {row['loss_last']} |")
print()

print("### 表 4｜三個模型的成功率隨 N 的變化（每格 3 個 seed 合計 600 集；括號是 seed 1000／1001／1002 各自的成功率）")
print()
print("| 模型 | 評估 | N=10 | N=25 | N=50 |")
print("|---|---|---|---|---|")
for model in models:
    for version in ["前", "後"]:
        line = f"| {names[model]} | 修正{version} |"
        for n in ns:
            s, e = total(version, model, n, seeds, tasks)
            seed_text = []
            for seed in seeds:
                s1, e1 = total(version, model, n, [seed], tasks)
                seed_text.append(f"{100 * s1 / e1:.1f}")
            # "／".join：用全形斜線把 3 個 seed 的數字接成一個字串
            line = line + f" {100 * s / e:.1f}%（{'／'.join(seed_text)}） |"
        print(line)
print()

print("### 表 5｜N 變大時成功率的變化（百分點；括號是兩個 600 集成功率相減的 95% 區間，以及 3 個 seed 是否完全分開）")
print()
print("| 模型 | 評估 | N=10 → 25 | N=25 → 50 | N=10 → 50 |")
print("|---|---|---|---|---|")
# change[(模型, 前／後)] = (N=10 → 50 的變化, 它的變異數)，給下面第 3 題的比較用
change = {}
for model in models:
    for version in ["前", "後"]:
        line = f"| {names[model]} | 修正{version} |"
        for n_a, n_b in [(10, 25), (25, 50), (10, 50)]:
            s_a, e_a = total(version, model, n_a, seeds, tasks)
            s_b, e_b = total(version, model, n_b, seeds, tasks)
            p_a = s_a / e_a
            p_b = s_b / e_b
            # 常態近似；兩邊評在同一批起始位置上，不是獨立樣本，所以這個區間只是粗估
            var = p_a * (1 - p_a) / e_a + p_b * (1 - p_b) / e_b
            change[(model, version)] = (p_b - p_a, var)
            seed_a = []
            seed_b = []
            for seed in seeds:
                s1, e1 = total(version, model, n_a, [seed], tasks)
                seed_a.append(s1 / e1)
                s1, e1 = total(version, model, n_b, [seed], tasks)
                seed_b.append(s1 / e1)
            # 3 對 3 完全分開時，排列檢定的雙尾 p 值是 2/20 = 0.10
            separated = "seed 不分開"
            if min(seed_b) > max(seed_a) or max(seed_b) < min(seed_a):
                separated = "seed 完全分開"
            line = line + f" {100 * (p_b - p_a):+.1f}（±{196 * math.sqrt(var):.1f}，{separated}） |"
        print(line)
print()

# 迴圈最後一輪是 N=10 → 50，所以 change 裡留下的是 N=10 → 50 的變化
print("第 3 題：X-VLA 的 N=10 → 50 變化減掉 SmolVLA 的（百分點，95% 區間）")
for version in ["前", "後"]:
    d_x, var_x = change[("xvla", version)]
    d_s, var_s = change[("smolvla", version)]
    print(f"- 修正{version}：{100 * (d_x - d_s):+.1f}（±{196 * math.sqrt(var_x + var_s):.1f}）")
