# 從 runs.csv、S5_runs.csv、S_configs.csv 與 train.log 產生 S3 報告用的 markdown 表格：練更久有沒有改善（課程專題支線）
# 用法：python course_ml/train_vla/s3_tables.py
import csv
import re

tasks = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
# 受第 0 幀錯誤影響的 5 個任務（S5_frame0_fix.md 第 4 節）
frame0_tasks = ["reach-v3", "drawer-open-v3", "box-close-v3", "pick-place-v3", "assembly-v3"]
# 每個 checkpoint 是 (表格裡的名稱, model 欄, 步數)；R 是同 N、同 seed、R 階段訓練到最後的 checkpoint
checkpoints = [("R smolvla 20k", "smolvla", "R"),
               ("smolvla_long 20k", "smolvla_long", "steps=20000"),
               ("smolvla_long 40k", "smolvla_long", "steps=40000"),
               ("smolvla_long 60k", "smolvla_long", "steps=60000"),
               ("R act 49k", "act", "R"),
               ("act_long 49k", "act_long", "steps=49000"),
               ("act_long 98k", "act_long", "steps=98000"),
               ("act_long 147k", "act_long", "steps=147000")]

# 成功集數與集數，key 是 (前／後, model, 步數, 任務)；前 = 原評估（runs.csv），後 = 第 0 幀修正後的重評（S5_runs.csv）
n_success = {}
n_episodes = {}
for version, path in [("前", "course_ml/results/runs.csv"), ("後", "course_ml/results/S5_runs.csv")]:
    for row in csv.DictReader(open(path)):
        model = row["model"].replace("_f0fix", "")
        if row["n_demos"] == "50" and row["train_seed"] == "1000" and model in ["smolvla", "smolvla_long", "act", "act_long"]:
            step = "R"
            if model.endswith("_long"):
                # runs.csv 的 note 尾巴多一個空格，先去掉
                step = row["note"].strip()
            key = (version, model, step, row["task"])
            # 用加總不用覆蓋：同一格若有重複的列，集數會超過 20，表上看得出來
            n_success[key] = n_success.get(key, 0) + int(row["n_success"])
            n_episodes[key] = n_episodes.get(key, 0) + int(row["n_episodes"])

print("### 表 1｜整體成功率（N=50、訓練 seed 1000；每格 200 集，受影響、不受影響各 100 集）")
print()
print("| checkpoint | 修正前 | 修正後 | 後 − 前（百分點） | 受影響 5 任務：前 → 後 | 不受影響 5 任務：前 → 後 |")
print("|---|---|---|---|---|---|")
for name, model, step in checkpoints:
    line = "| " + name + " |"
    rate = {}
    group = {}
    for version in ["前", "後"]:
        s = 0
        e = 0
        affected = 0
        for task in tasks:
            s = s + n_success[(version, model, step, task)]
            e = e + n_episodes[(version, model, step, task)]
            if task in frame0_tasks:
                affected = affected + n_success[(version, model, step, task)]
        rate[version] = 100 * s / e
        group[version] = [affected, s - affected]
        line = line + f" {rate[version]:.1f}%（{s}/{e}） |"
    line = line + f" {rate['後'] - rate['前']:+.1f} |"
    line = line + f" {group['前'][0]} → {group['後'][0]} | {group['前'][1]} → {group['後'][1]} |"
    print(line)
print()

print("### 表 2｜各任務（成功集數，每格 20 集；前 → 後；＊ 是受第 0 幀影響的任務）")
print()
header = "| 任務 |"
divider = "|---|"
for name, model, step in checkpoints:
    header = header + " " + name + " |"
    divider = divider + "---|"
print(header)
print(divider)
for task in tasks:
    line = "| " + task + " |"
    if task in frame0_tasks:
        line = "| " + task + " ＊ |"
    for name, model, step in checkpoints:
        line = line + f" {n_success[('前', model, step, task)]} → {n_success[('後', model, step, task)]} |"
    print(line)
print()

# train.log 每 100 步一行 loss（第 k 行是第 100k 步）；同一行前面混著進度列，取這一行最後一個前面是空白的 loss: 和 lr:
# （前面要是空白：ACT 的同一行還有 l1_loss:、kld_loss:，不能抓到它們）
logs = {"R smolvla": "course_ml/outputs/r/smolvla_n50_s1000/train.log",
        "smolvla_long": "course_ml/outputs/s/smolvla_long_n50_s1000/train.log",
        "R act": "course_ml/outputs/r/act_n50_s1000/train.log",
        "act_long": "course_ml/outputs/s/act_long_n50_s1000/train.log"}
loss = {}
lr = {}
for name in logs:
    loss[name] = []
    lr[name] = []
    for line in open(logs[name]):
        if "loss:" in line:
            loss[name].append(re.findall(r"\sloss:([0-9.]+)", line)[-1])
            lr[name].append(re.findall(r"\slr:([0-9.e+-]+)", line)[-1])

print("### 表 3｜訓練 loss 與學習率（train.log 每 100 步一行）")
print()
for r_name, long_name, steps in [("R smolvla", "smolvla_long", [100, 500, 1000, 5000, 10000, 20000, 30000, 40000, 60000]),
                                 ("R act", "act_long", [100, 500, 1000, 5000, 10000, 49000, 98000, 147000])]:
    print(f"| 步數 | {r_name}：loss | {r_name}：lr | {long_name}：loss | {long_name}：lr |")
    print("|---|---|---|---|---|")
    for step in steps:
        i = step // 100 - 1
        # :, 是加上千位分隔的逗號
        line = f"| {step:,} |"
        for name in [r_name, long_name]:
            if i < len(loss[name]):
                line = line + f" {loss[name][i]} | {lr[name][i]} |"
            else:
                line = line + " — | — |"
        print(line)
    # 兩個 run 的 loss 從第幾步開始不同（只比到 R 的最後一步）
    first = "到 R 的最後一步都相同"
    for i in range(len(loss[r_name])):
        if loss[r_name][i] != loss[long_name][i]:
            first = f"第 {(i + 1) * 100:,} 步（{r_name} {loss[r_name][i]}，{long_name} {loss[long_name][i]}）"
            break
    print()
    print(f"{r_name} 與 {long_name} 的 loss 第一次不同：{first}")
    print()

print("### 表 4｜時間與訓練數字（S_configs.csv）")
print()
print("| 設定 | 評估的 checkpoint | 總步數 | steps/s | 訓練 | 評估 | max_memory_reserved (GiB) | nvidia-smi 峰值／開始前 (MiB) | loss@100 → 最後 |")
print("|---|---|---|---|---|---|---|---|---|")
for row in csv.DictReader(open("course_ml/results/S_configs.csv")):
    if row["stage"] == "S3":
        times = []
        for t in [int(float(row["train_time_s"])), int(float(row["eval_time_s"]))]:
            # 秒換成 h:mm
            times.append(f"{t // 3600}:{t % 3600 // 60:02d}")
        print(f"| {row['config']} | {row['eval_dir']} | {row['steps']} | {row['steps_per_s']} | {times[0]} | {times[1]} | "
              f"{row['max_memory_reserved_gib']} | {row['nvsmi_peak_mib']}／{row['nvsmi_baseline_mib']} | {row['loss_100']} → {row['loss_last']} |")
