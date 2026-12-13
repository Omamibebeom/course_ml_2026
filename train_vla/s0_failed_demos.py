# S0 第一項：用 R 階段本機資料集（500 集）的 next.success 欄位，列出最後沒有成功的示範
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s0_failed_demos.py
import csv
import glob

import pyarrow.parquet as pq

DATA_DIR = "course_ml/outputs/r/dataset/data/chunk-000"
TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]

# 原資料集每集的任務名稱與幀數
orig_task = {}
orig_frames = {}
for row in csv.DictReader(open("course_ml/data/episodes.csv")):
    orig_task[int(row["episode_index"])] = row["task_name"]
    orig_frames[int(row["episode_index"])] = int(row["num_frames"])

# 本機資料集的第 k 集 = 這 10 個任務 500 集中第 k 小的原 episode_index（R0 的規則）
orig_ids = sorted(ep for ep in orig_task if orig_task[ep] in TASKS)
print("episodes in the 10 tasks:", len(orig_ids))

# N=10、25 用到哪些原 episode_index（splits.csv）
in_split = {}
for row in csv.DictReader(open("course_ml/data/splits.csv")):
    ep = int(row["episode_index"])
    n = int(row["n_demos"])
    if ep not in in_split or n < in_split[ep]:
        in_split[ep] = n

# 只讀需要的欄位，不讀影像
columns = ["episode_index", "frame_index", "next.success", "next.reward"]
episodes = {}
for path in sorted(glob.glob(DATA_DIR + "/*.parquet")):
    table = pq.read_table(path, columns=columns).to_pydict()
    for i in range(len(table["episode_index"])):
        ep = table["episode_index"][i]
        if ep not in episodes:
            episodes[ep] = []
        success = table["next.success"][i]
        if isinstance(success, list):  # 欄位 shape 是 [1]，可能讀成長度 1 的串列
            success = success[0]
        reward = table["next.reward"][i]
        if isinstance(reward, list):
            reward = reward[0]
        episodes[ep].append((table["frame_index"][i], bool(success), reward))

print("episodes read:", len(episodes), "| frames:", sum(len(v) for v in episodes.values()))

rows = []
for ep in sorted(episodes):
    frames = sorted(episodes[ep])
    orig = orig_ids[ep]
    success_frames = [f[0] for f in frames if f[1]]
    first_success = success_frames[0] if success_frames else None
    rows.append({
        "local_episode": ep,
        "orig_episode": orig,
        "task": orig_task[orig],
        "n_frames": len(frames),
        "n_frames_episodes_csv": orig_frames[orig],
        "last_success": frames[-1][1],
        "any_success": len(success_frames) > 0,
        "first_success_frame": first_success,
        "n_success_frames": len(success_frames),
        "max_reward": max(f[2] for f in frames),
        "smallest_n_using_it": in_split.get(orig, "-"),
    })

print()
print("per task: episodes / last frame success / any frame success / 500 frames")
for task in TASKS:
    task_rows = [r for r in rows if r["task"] == task]
    print(f"  {task:16s} {len(task_rows):3d} / {sum(r['last_success'] for r in task_rows):3d} / "
          f"{sum(r['any_success'] for r in task_rows):3d} / {sum(r['n_frames'] == 500 for r in task_rows):3d}")

print()
print("episodes whose LAST frame is not a success:")
keys = ["local_episode", "orig_episode", "task", "n_frames", "n_frames_episodes_csv", "last_success",
        "any_success", "first_success_frame", "n_success_frames", "max_reward", "smallest_n_using_it"]
print("  " + ",".join(keys))
for r in rows:
    if not r["last_success"]:
        print("  " + ",".join(str(r[k]) for k in keys))

print()
print("episodes with 500 frames:")
for r in rows:
    if r["n_frames"] == 500:
        print("  " + ",".join(str(r[k]) for k in keys))

# 失敗示範在各 N 的訓練集裡佔幾集、幾幀（每個任務取 episode_index 最小的前 N 集）
print()
print("failed demos inside each training set (task, N: failed episodes / N, failed frames / all frames):")
for task in ["box-close-v3", "door-open-v3"]:
    task_rows = sorted([r for r in rows if r["task"] == task], key=lambda r: r["orig_episode"])  # 依原編號排序
    for n in [10, 25, 50]:
        used = task_rows[:n]
        failed = [r for r in used if not r["last_success"]]
        all_frames = sum(r["n_frames"] for r in used)
        failed_frames = sum(r["n_frames"] for r in failed)
        print(f"  {task} N={n}: {len(failed)} / {n} episodes, {failed_frames} / {all_frames} frames "
              f"({100 * failed_frames / all_frames:.1f}%)")

print()
print("frames per episode among successful ones: min", min(r["n_frames"] for r in rows if r["last_success"]),
      "max", max(r["n_frames"] for r in rows if r["last_success"]))
# 成功後還有沒有繼續走：成功的集裡，第一次成功的幀是不是最後一幀
not_last = [r for r in rows if r["last_success"] and r["first_success_frame"] != r["n_frames"] - 1]
print("successful episodes where the first success is not the last frame:", len(not_last))
for r in not_last[:10]:
    print("  " + ",".join(str(r[k]) for k in keys))
