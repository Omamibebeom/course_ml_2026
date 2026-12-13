# S0 第三項：drawer-open、reach 的 20 個評估位置：起始畫面、物體與目標座標，和訓練示範的座標範圍比較
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s0_positions.py
# 輸出：course_ml/outputs/s0_check/start_frames/<任務>/ep<k>_seed<seed>_step0.png（起始畫面，策略第一次看到的畫面）
#       與 _step1.png（走 1 步全 0 動作之後）、<任務>_grid.png（20 個位置的拼圖）、course_ml/results/S0_positions.csv
# 起始畫面用 lerobot 評估時同一個環境類別（lerobot/sim/integrations/metaworld.py 的 MetaworldEnv）、同樣的 reset(seed=999+k) 產生
# 已知現象：reset 會呼叫兩次 reset_model（metaworld/sawyer_xyz_env.py:677 與 gymnasium/envs/mujoco/mujoco_env.py:182），
#   第二次改了抽屜（drawer-open）或目標小球（reach）的位置後沒有重算，所以第 0 幀畫出來的是第一次抽到的位置，走 1 步後才跳到真正的位置
import csv
import glob
import os

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from lerobot.sim.integrations.metaworld import MetaworldEnv

TASKS = ["drawer-open-v3", "reach-v3"]
ALL_TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
             "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
OUT_DIR = "course_ml/outputs/s0_check"
VIDEO_CONFIGS = ["act_n50_s1000", "smolvla_n10_s1000"]  # 拿來核對起始畫面的評估影片（每個任務只錄前 10 集）

# ---- 1. 訓練示範第 0 幀的座標（R 階段本機資料集，500 集）----
orig_task = {}
for row in csv.DictReader(open("course_ml/data/episodes.csv")):
    orig_task[int(row["episode_index"])] = row["task_name"]
orig_ids = sorted(ep for ep in orig_task if orig_task[ep] in ALL_TASKS)  # 本機第 k 集 = 第 k 小的原編號

demo = {}  # demo[task] = 依原編號排序的 [(原編號, 第 0 幀的 39 維), ...]
for path in sorted(glob.glob("course_ml/outputs/r/dataset/data/chunk-000/*.parquet")):
    table = pq.read_table(path, columns=["episode_index", "frame_index", "observation.environment_state"]).to_pydict()
    for i in range(len(table["episode_index"])):
        if table["frame_index"][i] != 0:
            continue
        orig = orig_ids[table["episode_index"][i]]
        task = orig_task[orig]
        if task not in demo:
            demo[task] = []
        demo[task].append((orig, np.array(table["observation.environment_state"][i])))
for task in demo:
    demo[task].sort(key=lambda d: d[0])  # 依原編號排序，前 N 集就是 N 的訓練集

# 18 個設定中每個位置成功幾次（S0_per_episode.csv）
n_success = {}
for row in csv.DictReader(open("course_ml/results/S0_per_episode.csv")):
    n_success[(row["task"], int(row["episode"]))] = (int(row["n_success"]), int(row["n_success_smolvla"]), int(row["n_success_act"]))

envs = {}  # 環境都不關：同一個程式裡關掉一個再建下一個，之後的畫面會變全黑（2026-12-13 實測 reach 第 2 張起全黑）
csv_rows = []
for task in TASKS:
    print("=" * 100)
    print(task)
    demo_obj = np.array([d[1][4:7] for d in demo[task]])     # 第 0 幀的物體座標（drawer-open 是把手，受上面的現象影響）
    demo_goal = np.array([d[1][36:39] for d in demo[task]])  # 目標座標（真正的位置）
    if task == "drawer-open-v3":
        demo_key = demo_goal[:, 0:1]  # 抽屜真正的 x = 目標的 x（sawyer_drawer_open_v3.py:109-111）；y、z 固定
    else:
        demo_key = demo_goal          # reach 要碰的是目標點
    for n in [10, 25, 50]:
        print(f"  demo N={n:2d} obj  obs[4:7]   min {demo_obj[:n].min(0).round(4)} max {demo_obj[:n].max(0).round(4)}")
        print(f"  demo N={n:2d} goal obs[36:39] min {demo_goal[:n].min(0).round(4)} max {demo_goal[:n].max(0).round(4)}")

    # ---- 2. 評估的 20 個位置：同一個環境類別、同樣的 reset seed ----
    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos")
    envs[task] = env
    os.makedirs(f"{OUT_DIR}/start_frames/{task}", exist_ok=True)
    images0 = []
    images1 = []
    for k in range(1, 21):
        seed = 999 + k
        obs, info = env.reset(seed=seed)
        raw = env._env  # 底下的 Meta-World 環境，用來讀座標
        if task == "drawer-open-v3":
            true_obj = np.array(raw.model.body("drawer").pos)   # 這一集抽屜真正的位置
            shown = np.array(raw.data.body("drawer").xpos)      # 第 0 幀畫出來的位置
        else:
            true_obj = np.array(raw._get_pos_objects())         # 桌上的圓柱（reach 不用碰它）
            shown = np.array(raw.data.site("goal").xpos)        # 第 0 幀畫出來的目標小球位置
        true_goal = np.array(raw._target_pos)
        hand = np.array(raw.tcp_center)
        images0.append(obs["pixels"].copy())
        obs1, reward, terminated, truncated, info1 = env.step(np.zeros(4, dtype=np.float32))
        images1.append(obs1["pixels"].copy())
        if task == "drawer-open-v3":
            shown1 = np.array(raw.data.body("drawer").xpos)
        else:
            shown1 = np.array(raw.data.site("goal").xpos)
        Image.fromarray(images0[-1]).save(f"{OUT_DIR}/start_frames/{task}/ep{k:02d}_seed{seed}_step0.png")
        Image.fromarray(images1[-1]).save(f"{OUT_DIR}/start_frames/{task}/ep{k:02d}_seed{seed}_step1.png")

        if task == "drawer-open-v3":
            key = true_goal[0:1]
        else:
            key = true_goal
        nearest = [float(np.linalg.norm(demo_key[:n] - key, axis=1).min()) for n in [10, 25, 50]]
        inside = bool(np.all(key >= demo_key.min(0)) and np.all(key <= demo_key.max(0)))
        shift = float(np.linalg.norm(true_goal - shown) if task == "reach-v3" else np.linalg.norm(true_obj - shown))
        shift1 = float(np.linalg.norm(true_goal - shown1) if task == "reach-v3" else np.linalg.norm(true_obj - shown1))
        s = n_success[(task, k)]
        csv_rows.append([task, k, seed, s[0], s[1], s[2]] + [round(float(v), 4) for v in true_obj]
                        + [round(float(v), 4) for v in true_goal] + [round(float(v), 4) for v in shown]
                        + [round(shift, 4)] + [round(v, 4) for v in nearest] + [inside])
        print(f"  ep{k:02d} seed {seed} success {s[0]:2d}/18 ({s[1]}/{s[2]}) | true obj {true_obj.round(4)} | true goal {true_goal.round(4)} "
              f"| shown at step0 {shown.round(4)} | shift {shift:.4f} (after step1 {shift1:.4f}) | nearest demo N=10/25/50 "
              f"{nearest[0]:.4f} {nearest[1]:.4f} {nearest[2]:.4f} | inside N=50 range {inside} | hand {hand.round(3)}")

    # ---- 3. 核對：重建的起始畫面和評估影片第 1 幀是否同一個位置（每支影片找最像的重建畫面）----
    for config in VIDEO_CONFIGS:
        matches = []
        for k in range(1, 11):
            container = av.open(f"course_ml/outputs/r/{config}/eval/videos/{task}_0/eval_episode_{k - 1}.mp4")
            frame = next(container.decode(video=0)).to_ndarray(format="rgb24").astype(np.float32)
            container.close()
            diffs = [float(np.abs(frame - images0[j].astype(np.float32)).mean()) for j in range(20)]
            best = int(np.argmin(diffs)) + 1
            second = sorted(diffs)[1]
            matches.append((k, best, diffs[k - 1], second))
        print(f"  video check ({config}): video ep -> best matching rebuilt ep (mean |diff| to same ep, 2nd smallest)")
        print("    " + " ".join(f"{k}->{b}({d:.2f},{s:.2f})" for k, b, d, s in matches))
        print("    all match:", all(k == b for k, b, d, s in matches))
    print("  image brightness step0:", [round(float(im.mean()), 1) for im in images0])

    # ---- 4. 拼圖：4 欄 × 5 列，每格左邊是第 0 幀、右邊是走 1 步後，標集數、seed、18 個設定中成功幾次 ----
    cell_w = 2 * 200 + 10
    cell_h = 200 + 24
    grid = Image.new("RGB", (4 * cell_w, 5 * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    for k in range(1, 21):
        x = ((k - 1) % 4) * cell_w
        y = ((k - 1) // 4) * cell_h
        grid.paste(Image.fromarray(images0[k - 1]).resize((200, 200)), (x, y + 22))
        grid.paste(Image.fromarray(images1[k - 1]).resize((200, 200)), (x + 200, y + 22))
        s = n_success[(task, k)]
        draw.text((x + 4, y + 5), f"ep{k:02d} seed {999 + k}  success {s[0]}/18  (left: step 0, right: step 1)", fill=(25, 25, 25))
    grid.save(f"{OUT_DIR}/start_frames/{task}_grid.png")

    print("  demo frame 0 per episode: orig_episode | obj obs[4:7] | goal obs[36:39]")
    for d in demo[task]:
        print(f"    {d[0]} | {d[1][4:7].round(4)} | {d[1][36:39].round(4)}")

out = open("course_ml/results/S0_positions.csv", "w", newline="")
writer = csv.writer(out)
writer.writerow(["task", "episode", "reset_seed", "n_success_of_18", "n_success_smolvla_of_9", "n_success_act_of_9",
                 "obj_x", "obj_y", "obj_z", "goal_x", "goal_y", "goal_z", "shown_step0_x", "shown_step0_y", "shown_step0_z",
                 "shift_step0", "nearest_demo_n10", "nearest_demo_n25", "nearest_demo_n50", "inside_demo_range_n50"])
writer.writerows(csv_rows)
out.close()
print("wrote course_ml/results/S0_positions.csv and", OUT_DIR)
