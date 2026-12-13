# 依 course_ml/outputs/r/ 的狀態重寫 course_ml/results/R_progress.md（一行一個設定：狀態、成功率、花費時間）
# 與 course_ml/results/R_configs.csv（每個設定的完整指令、steps/s、記憶體、訓練總時間、loss@100 與最後一步的 loss）
# 用法：python course_ml/train_vla/r_progress.py（佇列每換一個狀態就執行一次；也可以手動執行）。兩個檔都整個重寫，不要手動改
import csv
import datetime
import json
import os

R = "course_ml/outputs/r"
configs = []
for seed in [1000, 1001, 1002]:
    for job in ["smolvla_n50", "act_n50", "smolvla_n10", "smolvla_n25", "act_n10", "act_n25"]:
        configs.append(job + "_s" + str(seed))


def read_text(path):
    # 檔案還沒產生（設定還沒跑到）時回傳空字串
    if os.path.exists(path):
        return open(path, encoding="utf-8").read().strip()
    return ""


def minutes(path):
    # *_time.txt 是開始與結束的 date +%s；回傳經過的分鐘數，還沒跑完時回傳 None
    text = read_text(path)
    if len(text.split()) != 2:
        return None
    return (int(text.split()[1]) - int(text.split()[0])) / 60


def h_mm(m):
    if m is None:
        return ""
    return f"{int(m // 60)}:{int(m % 60):02d}"


now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
out = ["# R 階段進度（課程專題，機器 A）", "",
       f"> 由 `course_ml/train_vla/r_progress.py` 依 `course_ml/outputs/r/` 的狀態產生（{now}），不要手動改。",
       "> 佇列：`course_ml/train_vla/r_queue.sh`（tmux session `r_queue`）。狀態是「訓練中／評估中」但佇列沒有在跑，代表上次被中斷；重跑佇列會從那裡接著做。",
       "> 時間是 `date +%s` 量的牆上時間（h:mm）。", ""]
stop = read_text(R + "/STOP")
if stop != "":
    out += [f"**停止：{stop}**", "", "佇列已停，等使用者決定。處理完刪掉 `course_ml/outputs/r/STOP` 再重跑佇列。", ""]
out.append("- 資料：本機資料集 `local/metaworld_r10_clip`（`course_ml/outputs/r/dataset`；10 個任務 × 50 集，動作裁到 [-1, 1]；R0 建立與驗證）。"
           "N=10、25 用 `--dataset.episodes` 選集，清單在 `course_ml/data/splits.csv`。")
r1 = read_text(R + "/r1_test200/train_summary.json")
if r1 != "":
    r1 = json.loads(r1)
    out.append(f"- R1 指令確認（SmolVLA N=50 seed 1000，200 步）：loss@100 {r1['loss_100']} → @200 {r1['loss_last']}；"
               f"max_memory_reserved {r1['max_memory_reserved_gib']} GiB。")
r2 = read_text(R + "/r2_act2000/train_summary.json")
if r2 != "":
    r2 = json.loads(r2)
    out.append(f"- R2（ACT N=50 seed 1000，2,000 步）：steps/s {r2['steps_per_s']}；max_memory_reserved {r2['max_memory_reserved_gib']} GiB；"
               f"nvidia-smi 峰值 {r2['nvsmi_peak_mib']} MiB（基準 {r2['nvsmi_baseline_mib']}）；loss@100 {r2['loss_100']} → @2000 {r2['loss_last']}。")
formula = read_text(R + "/act_steps_formula.txt")
if formula == "":
    formula = "R2 還沒跑"
out.append("- ACT 步數（R2）：" + formula)
# ACT 的設定與骨幹權重的決定，寫在表頭讓組員知道
out.append("- ACT 設定：LeRobot 0.7.0 預設（ResNet18 骨幹載入 ImageNet 預訓練權重並跟著訓練，chunk_size 100、n_action_steps 100、學習率 1e-5），"
           "輸入只用影像與 4 維狀態。骨幹用 ImageNet 權重是 Claude 的建議，使用者 2026-12-12 同意。")
out.append("- 各任務結果：`course_ml/results/runs.csv`；每個設定的完整指令與數字：`course_ml/results/R_configs.csv`。")
out += ["", "| # | 設定 | 狀態 | 成功率（成功集數／集數） | 訓練 | 評估 | 合計 | 備註 |", "|---|---|---|---|---|---|---|---|"]

csv_rows = []
for i, config in enumerate(configs):
    d = R + "/" + config
    if os.path.exists(d + "/DONE"):
        status = "完成"
    elif os.path.exists(d + "/EVAL_DONE"):
        status = "評估完，記錄中"
    elif os.path.exists(d + "/TRAIN_DONE") and os.path.exists(d + "/eval.log"):
        status = "評估中"
    elif os.path.exists(d + "/TRAIN_DONE"):
        status = "訓練完，等評估"
    elif os.path.exists(d + "/train.log"):
        status = "訓練中"
    else:
        status = "等待"

    n_success = ""
    n_episodes = ""
    rate = ""
    eval_s = ""
    if os.path.exists(d + "/EVAL_DONE"):
        info = json.load(open(d + "/eval/eval_info.json"))
        n_success = sum(task["n_success"] for task in info["per_task"])
        n_episodes = sum(task["n_episodes"] for task in info["per_task"])
        rate = f"{100 * n_success / n_episodes:.1f} %（{n_success}／{n_episodes}）"
        eval_s = round(info["overall"]["eval_s"])

    summary = {}
    if read_text(d + "/train_summary.json") != "":
        summary = json.loads(read_text(d + "/train_summary.json"))
    notes = read_text(d + "/note.txt").replace("\n", "；")
    reserved = summary.get("max_memory_reserved_gib")
    if reserved is not None and reserved > 24:
        notes += f"；max_memory_reserved {reserved} GiB 超出 24 GB（WSL 溢出），steps/s 不採用"

    t_train = minutes(d + "/train_time.txt")
    t_eval = minutes(d + "/eval_time.txt")
    t_total = None
    if t_train is not None and t_eval is not None:
        t_total = t_train + t_eval
    out.append(f"| {i + 1} | `{config}` | {status} | {rate} | {h_mm(t_train)} | {h_mm(t_eval)} | {h_mm(t_total)} | {notes} |")

    model, n_part, seed_part = config.split("_")
    csv_rows.append({
        "config": config, "model": model, "n_demos": n_part[1:], "train_seed": seed_part[1:], "status": status,
        "steps": summary.get("last_step", ""), "batch_size": 16,
        "steps_per_s": summary.get("steps_per_s", ""),
        "max_memory_reserved_gib": summary.get("max_memory_reserved_gib", ""),
        "max_memory_allocated_gib": summary.get("max_memory_allocated_gib", ""),
        "nvsmi_peak_mib": summary.get("nvsmi_peak_mib", ""), "nvsmi_baseline_mib": summary.get("nvsmi_baseline_mib", ""),
        "loss_100": summary.get("loss_100", ""), "loss_last": summary.get("loss_last", ""),
        "train_time_s": summary.get("train_time_s", ""), "eval_time_s": "" if t_eval is None else round(t_eval * 60),
        "lerobot_eval_s": eval_s, "n_success": n_success, "n_episodes": n_episodes,
        "train_cmd": read_text(d + "/train_cmd.txt"), "eval_cmd": read_text(d + "/eval_cmd.txt"), "note": notes,
    })

open("course_ml/results/R_progress.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
with open("course_ml/results/R_configs.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
    writer.writeheader()
    writer.writerows(csv_rows)
print("wrote course_ml/results/R_progress.md and course_ml/results/R_configs.csv")
