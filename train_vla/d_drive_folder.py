# D：整理要放 Google Drive 的資料夾（用複製，不搬移原始輸出）
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/d_drive_folder.py
#   重跑會補上新的影片（已存在的不重複複製）、重寫 01_videos/index.csv；S1、S5 的評估還沒跑完的設定會跳過
# 資料夾：C:\Users\User\Desktop\Hong_Vla\course_ml_drive（使用者 2026-12-13 同意這個例外放在 /mnt/c）
import csv
import json
import os
import shutil

DRIVE = "/mnt/c/Users/User/Desktop/Hong_Vla/course_ml_drive"

# 每一列：(index.csv 的 model 欄, N, 訓練 seed, eval_info.json 的路徑)
ENTRIES = []
for model in ["smolvla", "act"]:
    for n in [10, 50]:
        ENTRIES.append((model, n, 1000, f"course_ml/results/eval_raw/{model}_n{n}_s1000.json"))
for model in ["smolvla_nas10", "act_nas25"]:  # S1：N=50 的 checkpoint，評估時縮短每段連續執行的步數
    for seed in [1000, 1001, 1002]:
        ENTRIES.append((model, 50, seed, f"course_ml/results/eval_raw_s1/{model}_n50_s{seed}.json"))
for model in ["smolvla_f0fix", "act_f0fix"]:  # S5：N=50 的 checkpoint，R 的原設定，評估環境修正第 0 幀
    for seed in [1000, 1001, 1002]:
        ENTRIES.append((model, 50, seed, f"course_ml/results/eval_raw_s5/{model}_n50_s{seed}.json"))

for folder in ["01_videos", "02_figures", "03_report", "04_slides"]:
    os.makedirs(f"{DRIVE}/{folder}", exist_ok=True)

rows = []
copied = 0
for model, n, seed, info_path in ENTRIES:
    if not os.path.exists(info_path):
        print("skip (no eval yet):", info_path)
        continue
    info = json.load(open(info_path))
    for task_info in info["per_task"]:
        task = task_info["task_group"]
        successes = task_info["metrics"]["successes"]
        video_paths = task_info["metrics"]["video_paths"]  # lerobot-eval 每個任務只錄前 10 集，依集數排列
        for i in range(len(video_paths)):
            label = "success" if successes[i] else "fail"
            rel = f"{model}_n{n}_s{seed}/{task}/ep{i + 1:02d}_{label}.mp4"
            dst = f"{DRIVE}/01_videos/{rel}"
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                shutil.copyfile(video_paths[i], dst)
                copied += 1
            # 第 k 集（1 起算）的 reset seed = 999 + k（lerobot_eval.py:583-585，--seed=1000）
            rows.append([model, n, seed, task, i + 1, 1000 + i, int(successes[i]), rel])

out = open(f"{DRIVE}/01_videos/index.csv", "w", newline="", encoding="utf-8")
writer = csv.writer(out)
writer.writerow(["model", "n_demos", "train_seed", "task", "episode", "reset_seed", "success", "video_path"])
writer.writerows(rows)
out.close()

# S0 的起始畫面圖：拼圖放 02_figures/，每個位置的單張放 02_figures/S0_start_frames/<任務>/
src_dir = "course_ml/outputs/s0_check/start_frames"
for task in ["drawer-open-v3", "reach-v3"]:
    shutil.copyfile(f"{src_dir}/{task}_grid.png", f"{DRIVE}/02_figures/S0_{task}_start_frames_grid.png")
    os.makedirs(f"{DRIVE}/02_figures/S0_start_frames/{task}", exist_ok=True)
    for name in sorted(os.listdir(f"{src_dir}/{task}")):
        shutil.copyfile(f"{src_dir}/{task}/{name}", f"{DRIVE}/02_figures/S0_start_frames/{task}/{name}")

# 檔案數與總大小
n_files = 0
n_bytes = 0
n_videos = 0
for root, dirs, files in os.walk(DRIVE):
    for name in files:
        n_files += 1
        n_bytes += os.path.getsize(os.path.join(root, name))
        if name.endswith(".mp4"):
            n_videos += 1
print(f"index.csv rows: {len(rows)} | videos copied this run: {copied}")
print(f"folder: {n_files} files ({n_videos} mp4), {n_bytes / 1e6:.1f} MB")
