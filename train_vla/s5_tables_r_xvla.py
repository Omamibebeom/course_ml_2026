# S5 延伸 2：R 的 18 個設定（ACT、SmolVLA × N=10、25、50 × 3 個 seed）與 S4 的 X-VLA 9 個設定，修正第 0 幀前後並排，印出 markdown 表
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s5_tables_r_xvla.py
# 修正前：R 用 results/eval_raw/，X-VLA 用 outputs/s/xvla_n<N>_s<seed>/eval/eval_info.json（訓練視窗的輸出，只讀）
# 修正後：results/eval_raw_s5/<模型>_f0fix_n<N>_s<seed>.json
# 全部評估都用 --seed=1000，同一任務第 k 集的起始位置相同，可以逐集配對
import json
import os

TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
AFFECTED = ["reach-v3", "drawer-open-v3", "box-close-v3", "pick-place-v3", "assembly-v3"]  # S0：第 0 幀物體位置偏移的任務
UNAFFECTED = [t for t in TASKS if t not in AFFECTED]  # 列表推導：TASKS 裡不在 AFFECTED 的任務
SEEDS = [1000, 1001, 1002]
NS = [10, 25, 50]
MODELS = ["act", "smolvla", "xvla"]

# success[(模型, N, seed, "pre" 或 "post")][task] = 20 個 True/False；修正後還沒跑完的設定不放進來
success = {}
eval_s = {}
for model in MODELS:
    for n in NS:
        for seed in SEEDS:
            post_path = f"course_ml/results/eval_raw_s5/{model}_f0fix_n{n}_s{seed}.json"
            if model == "xvla":
                pre_path = f"course_ml/outputs/s/xvla_n{n}_s{seed}/eval/eval_info.json"
            else:
                pre_path = f"course_ml/results/eval_raw/{model}_n{n}_s{seed}.json"
            if not os.path.exists(post_path):  # 還沒跑完的設定跳過
                continue
            for when, path in [("pre", pre_path), ("post", post_path)]:
                info = json.load(open(path))
                success[(model, n, seed, when)] = {t["task_group"]: t["metrics"]["successes"] for t in info["per_task"]}  # 字典推導：任務名 → 20 集成功與否
                eval_s[(model, n, seed, when)] = info["overall"]["eval_s"]


def count(model, n, seeds, when, tasks):
    # 指定 seed 與任務加總的成功集數與集數；沒有結果的 seed 不算
    a = 0
    k = 0
    for seed in seeds:
        if (model, n, seed, when) not in success:
            continue
        for task in tasks:
            a += sum(success[(model, n, seed, when)][task])
            k += len(success[(model, n, seed, when)][task])
    return a, k


def pct(a, k):
    # 成功率字串；沒有資料時印 —
    if k == 0:
        return "—"
    return f"{100 * a / k:.1f}%"


# 表 1：曲線（3 個 seed 加總，每格 600 集）：修正前 → 修正後
print("| 模型 | N=10 修正前 → 後 | N=25 修正前 → 後 | N=50 修正前 → 後 |")
print("|---|---|---|---|")
for model in MODELS:
    text = f"| {model} |"
    for n in NS:
        a, k = count(model, n, SEEDS, "pre", TASKS)
        b, k2 = count(model, n, SEEDS, "post", TASKS)
        text += f" {pct(a, k)} → **{pct(b, k2)}**（{k2} 集） |"
    print(text)
print()

# 表 2：每個 checkpoint（每格 200 集；受影響、不受影響各 100 集）
print("| 模型 | N | seed | 修正前 | 修正後 | 差 | 受影響 前 → 後（/100） | 不受影響 前 → 後（/100） |")
print("|---|---|---|---|---|---|---|---|")
for model in MODELS:
    for n in NS:
        for seed in SEEDS:
            if (model, n, seed, "post") not in success:
                continue
            a, k = count(model, n, [seed], "pre", TASKS)
            b, k = count(model, n, [seed], "post", TASKS)
            pa, k = count(model, n, [seed], "pre", AFFECTED)
            pb, k = count(model, n, [seed], "post", AFFECTED)
            ua, k = count(model, n, [seed], "pre", UNAFFECTED)
            ub, k = count(model, n, [seed], "post", UNAFFECTED)
            print(f"| {model} | {n} | {seed} | {a / 2:.1f}%（{a}） | {b / 2:.1f}%（{b}） | {(b - a) / 2:+.1f} | {pa} → {pb} | {ua} → {ub} |")
print()

# 表 3：各任務修正後的成功集數，括號是修正前（3 個 seed 加總，每格 /60）
columns = []
for model in MODELS:
    for n in NS:
        columns.append((model, n))
print("| 任務 | 第 0 幀偏移 | " + " | ".join(f"{model} N={n}" for model, n in columns) + " |")
print("|---|---|" + "---|" * len(columns))
for tasks, label in [([t], t) for t in TASKS] + [(AFFECTED, "**受影響 5 個**"), (UNAFFECTED, "**不受影響 5 個**")]:  # 先逐任務，最後兩列是分組加總
    if len(tasks) == 1:
        text = f"| {label} | {'有' if tasks[0] in AFFECTED else '無'} |"
    else:
        text = f"| {label} | |"
    for model, n in columns:
        a, k = count(model, n, SEEDS, "pre", tasks)
        b, k = count(model, n, SEEDS, "post", tasks)
        text += f" {b}（{a}） |"
    print(text)
print()

# 表 4：修正前 → 修正後逐集配對；不受影響的任務環境沒變，翻轉來自評估本身的隨機性
print("| 模型 | N | checkpoint 數 | 受影響：失敗 → 成功 | 受影響：成功 → 失敗 | 不受影響：失敗 → 成功 | 不受影響：成功 → 失敗 |")
print("|---|---|---|---|---|---|---|")
for model in MODELS:
    for n in NS:
        counts = [0, 0, 0, 0]
        n_ckpt = 0
        for seed in SEEDS:
            if (model, n, seed, "post") not in success:
                continue
            n_ckpt += 1
            for i, tasks in [(0, AFFECTED), (2, UNAFFECTED)]:
                for task in tasks:
                    for a, b in zip(success[(model, n, seed, "pre")][task], success[(model, n, seed, "post")][task]):  # zip：同一集的修正前與修正後成對取出
                        if not a and b:
                            counts[i] += 1
                        if a and not b:
                            counts[i + 1] += 1
        if n_ckpt > 0:
            print(f"| {model} | {n} | {n_ckpt} | {counts[0]} | {counts[1]} | {counts[2]} | {counts[3]} |")
print()

# 表 5：這次評估的時間與 GPU（整張卡的用量，含另一個視窗的程式）；S5、S5 延伸已經評過的不列
print("| 設定 | 開始 | lerobot-eval 的 eval_s | 牆上時間 | 開始時 GPU 已用 (MiB) / 使用率 | 評估期間 GPU 峰值 (MiB) |")
print("|---|---|---|---|---|---|")
for model in MODELS:
    for n in NS:
        for seed in SEEDS:
            folder = f"course_ml/outputs/s5/{model}_f0fix_n{n}_s{seed}"
            if (model, n, seed, "post") not in success or not os.path.exists(f"{folder}/eval_time.txt"):
                continue
            if model == "smolvla" and n != 25:  # S5（N=50）與 S5 延伸（N=10）已經評過
                continue
            if model == "act" and n == 50:  # S5 已經評過
                continue
            times = open(f"{folder}/eval_time.txt").read().split()
            base = open(f"{folder}/eval_baseline.txt").readline().split(",")
            peak = 0
            start = ""
            for row in open(f"{folder}/eval_nvsmi.csv"):
                parts = row.split(",")
                if len(parts) < 3:
                    continue
                if start == "":
                    start = parts[0].split()[1][:8]
                peak = max(peak, int(parts[1]))
            wall = int(times[1]) - int(times[0])
            print(f"| {model}_f0fix_n{n}_s{seed} | {start} | {eval_s[(model, n, seed, 'post')]:.0f} s | {wall // 60}:{wall % 60:02d} | "
                  f"{base[0].strip()} / {base[1].strip()}% | {peak} |")
