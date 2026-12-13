# S0 第二項：從 18 份 eval_raw 整理「每個任務 × 每個評估位置（第 1–20 集）」在 18 個設定中成功幾次
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s0_per_episode.py
# 輸出：course_ml/results/S0_per_episode.csv
# 第 k 集的 reset seed = 999 + k：lerobot-eval 每個任務都從 --seed=1000 開始，第 i 集（0 起算）用 1000 + i
#   （lerobot/scripts/lerobot_eval.py:583-585 與 :900）
import csv
import json

TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
CONFIGS = []
for model in ["smolvla", "act"]:
    for n in [10, 25, 50]:
        for seed in [1000, 1001, 1002]:
            CONFIGS.append(f"{model}_n{n}_s{seed}")

# success[config][task] = 20 個 True/False，依集數排列
success = {}
for config in CONFIGS:
    info = json.load(open(f"course_ml/results/eval_raw/{config}.json"))
    success[config] = {}
    for task_info in info["per_task"]:
        success[config][task_info["task_group"]] = task_info["metrics"]["successes"]

out = open("course_ml/results/S0_per_episode.csv", "w", newline="")
writer = csv.writer(out)
writer.writerow(["task", "episode", "reset_seed", "n_success", "n_configs", "n_success_smolvla", "n_success_act"] + CONFIGS)
for task in TASKS:
    for k in range(1, 21):
        flags = [int(success[config][task][k - 1]) for config in CONFIGS]
        n_smolvla = sum(flags[:9])
        n_act = sum(flags[9:])
        writer.writerow([task, k, 999 + k, n_smolvla + n_act, len(CONFIGS), n_smolvla, n_act] + flags)
out.close()

# 摘要：每個任務有幾個位置 18 個設定全成功、全失敗
print("task: positions with 18/18 success | 0/18 success | in between")
rows = list(csv.DictReader(open("course_ml/results/S0_per_episode.csv")))
for task in TASKS:
    counts = [int(r["n_success"]) for r in rows if r["task"] == task]
    always = [k + 1 for k in range(20) if counts[k] == 18]
    never = [k + 1 for k in range(20) if counts[k] == 0]
    print(f"  {task:16s} {len(always):2d} {always} | {len(never):2d} {never} | {20 - len(always) - len(never)}")

for task in ["drawer-open-v3", "reach-v3"]:
    print()
    print(task, "episode: n_success (smolvla / act)")
    for r in rows:
        if r["task"] == task:
            print(f"  ep{int(r['episode']):02d} seed {r['reset_seed']}: {int(r['n_success']):2d} ({r['n_success_smolvla']} / {r['n_success_act']})")
