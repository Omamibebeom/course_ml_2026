# 依 course_ml/outputs/s/ 的狀態重寫 course_ml/results/S_progress.md（一行一個評估：狀態、成功率、花費時間）
# 與 course_ml/results/S_configs.csv（每一行的完整指令、steps/s、記憶體、訓練總時間、loss@100 與最後一步的 loss）
# 用法：python course_ml/train_vla/s_progress.py（佇列每換一個狀態就執行一次；也可以手動執行）。兩個檔都整個重寫，不要手動改
# 和 r_progress.py 的差別：S3 一個設定有三個 checkpoint，每個 checkpoint 一行（訓練欄是整個加長訓練的時間，三行相同）
import csv
import datetime
import json
import os

S = "course_ml/outputs/s"
rows = []   # (階段, 設定, 評估資料夾名稱)
for seed in [1000, 1001, 1002]:
    for n in [50, 10]:
        rows.append(("S2", f"smolvla_noexpert_n{n}_s{seed}", "eval"))
for ckpt in ["020000", "040000", "060000"]:
    rows.append(("S3", "smolvla_long_n50_s1000", "eval_" + ckpt))
for ckpt in ["049000", "098000", "147000"]:
    rows.append(("S3", "act_long_n50_s1000", "eval_" + ckpt))
for seed in [1000, 1001, 1002]:
    for n in [50, 10, 25]:
        rows.append(("S4", f"xvla_n{n}_s{seed}", "eval"))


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
out = ["# S 階段進度（課程專題，機器 A，訓練佇列 S2–S4）", "",
       f"> 由 `course_ml/train_vla/s_progress.py` 依 `course_ml/outputs/s/` 的狀態產生（{now}），不要手動改。",
       "> 佇列：`course_ml/train_vla/s_queue.sh`（tmux session `s_queue`；S4 由 `s4_queue.sh` 接著跑）。"
       "狀態是「訓練中／評估中」但佇列沒有在跑，代表上次被中斷；重跑佇列會從那裡接著做。",
       "> 時間是 `date +%s` 量的牆上時間（h:mm）。", ""]
stop = read_text(S + "/STOP")
if stop != "":
    out += [f"**停止：{stop}**", "", "佇列已停，等使用者決定。處理完刪掉 `course_ml/outputs/s/STOP` 再重跑佇列。", ""]
out.append("- 資料、10 個任務、splits、評估方式和 R 階段相同（每任務 20 集、`--seed=1000`、`--eval.batch_size=5`）。")
out.append("- 另一個 Claude Code 視窗同時在跑評估（S0、S1），所以 steps/s 與時間只記錄，不和 R 階段比較；"
           "nvidia-smi 峰值可能含那個視窗的用量（max_memory_reserved 只算這個程序）。別的程式佔用 GPU 的停止門檻是 5 GB。")
out.append("- S2（smolvla_noexpert）：`--policy.type=smolvla --policy.load_vlm_weights=true`，另加 `--policy.pad_language_to=max_length "
           "--policy.prefix_length=0 --policy.num_expert_layers=0` 讓設定和 smolvla_base_mw 相同（比對：`course_ml/train_vla/s2_compare.py`）。"
           "相機 key 用資料集原本的 `observation.image`（fresh 初始化不接受 rename_map）。")
out.append("- S3：SmolVLA 60,000 步時學習率排程不縮放（warmup 1,000 步、cosine 到第 30,000 步降到 2.5e-6，之後維持），"
           "第 20,000 步的學習率約 2.7e-5，R 階段 20,000 步的設定在這一步已降到 2.5e-6，所以第一個 checkpoint 和 R 不是同一條件。"
           "ACT 沒有學習率排程（固定 1e-5），第 49,000 步和 R 的學習率條件相同。")
x2000 = read_text(S + "/xvla_2000/train_summary.json")
if x2000 != "":
    x2000 = json.loads(x2000)
    out.append(f"- S4 量測（X-VLA N=50 seed 1000，2,000 步）：steps/s {x2000['steps_per_s']}；max_memory_reserved {x2000['max_memory_reserved_gib']} GiB；"
               f"nvidia-smi 峰值 {x2000['nvsmi_peak_mib']} MiB（基準 {x2000['nvsmi_baseline_mib']}）；loss@100 {x2000['loss_100']} → @2000 {x2000['loss_last']}。")
formula = read_text(S + "/xvla_steps_formula.txt")
if formula == "":
    formula = "還沒量"
out.append("- X-VLA 步數：" + formula)
out.append("- S4 評估：X-VLA 照官方設定用 bfloat16，lerobot-eval 無法把 bfloat16 動作轉成 numpy（12/14 15:29 評估檢查兩次 TypeError 後停止）；"
           "使用者決定改用 `course_ml/train_vla/xvla_eval_fp32.py`：照原樣跑 lerobot-eval，只把 select_action 輸出的動作轉成 float32，模型仍用 bfloat16 計算。")
out.append("- 各任務結果：`course_ml/results/runs.csv`（model 欄：smolvla_noexpert、smolvla_long、act_long、xvla；S3 的 note 欄寫 steps=<步數>）；"
           "每一行的完整指令與數字：`course_ml/results/S_configs.csv`。")
out += ["", "| # | 階段 | 設定 | 評估的 checkpoint | 狀態 | 成功率（成功集數／集數） | 訓練 | 評估 | 備註 |",
        "|---|---|---|---|---|---|---|---|---|"]

csv_rows = []
for i, (stage, config, eval_name) in enumerate(rows):
    d = S + "/" + config
    if eval_name == "eval":
        eval_flag = d + "/EVAL_DONE"
        ckpt = "最後（last）"
    else:
        eval_flag = d + "/EVAL_" + eval_name[len("eval_"):] + "_DONE"
        ckpt = str(int(eval_name[len("eval_"):])) + " 步"
    if os.path.exists(eval_flag):
        status = "完成"
    elif os.path.exists(d + "/TRAIN_DONE") and os.path.exists(d + "/" + eval_name + ".log"):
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
    if os.path.exists(eval_flag):
        info = json.load(open(d + "/" + eval_name + "/eval_info.json"))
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
    t_eval = minutes(d + "/" + eval_name + "_time.txt")
    out.append(f"| {i + 1} | {stage} | `{config}` | {ckpt} | {status} | {rate} | {h_mm(t_train)} | {h_mm(t_eval)} | {notes} |")

    model, n_part, seed_part = config.rsplit("_", 2)   # smolvla_noexpert_n50_s1000 → smolvla_noexpert、n50、s1000
    csv_rows.append({
        "stage": stage, "config": config, "model": model, "n_demos": n_part[1:], "train_seed": seed_part[1:],
        "eval_dir": eval_name, "status": status, "steps": summary.get("last_step", ""),
        "batch_size": 8 if model == "xvla" else 16,
        "steps_per_s": summary.get("steps_per_s", ""),
        "max_memory_reserved_gib": summary.get("max_memory_reserved_gib", ""),
        "max_memory_allocated_gib": summary.get("max_memory_allocated_gib", ""),
        "nvsmi_peak_mib": summary.get("nvsmi_peak_mib", ""), "nvsmi_baseline_mib": summary.get("nvsmi_baseline_mib", ""),
        "loss_100": summary.get("loss_100", ""), "loss_last": summary.get("loss_last", ""),
        "train_time_s": summary.get("train_time_s", ""), "eval_time_s": "" if t_eval is None else round(t_eval * 60),
        "lerobot_eval_s": eval_s, "n_success": n_success, "n_episodes": n_episodes,
        "train_cmd": read_text(d + "/train_cmd.txt"), "eval_cmd": read_text(d + "/" + eval_name + "_cmd.txt"), "note": notes,
    })

open("course_ml/results/S_progress.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
with open("course_ml/results/S_configs.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
    writer.writeheader()
    writer.writerows(csv_rows)
print("wrote course_ml/results/S_progress.md and course_ml/results/S_configs.csv")
