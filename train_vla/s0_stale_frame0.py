# S0 附加檢查：10 個任務在評估的 20 個 reset seed 下，第 0 幀畫出來的物體與目標位置和真正的位置差多少
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s0_stale_frame0.py
# 輸出：course_ml/results/S0_stale_frame0.csv
# 方法：reset 後把模擬狀態複製一份，在複本上 mj_forward（重算所有物體與 site 的位置），和原本（也就是第 0 幀畫出來的）比較
#   原因：reset 呼叫兩次 reset_model（metaworld/sawyer_xyz_env.py:677、gymnasium/envs/mujoco/mujoco_env.py:182），
#   第二次改了 model 的位置但沒有重算，畫面與 obs 用的還是舊位置；走第 1 步時才更新
import copy
import csv

import mujoco
import numpy as np

from lerobot.sim.integrations.metaworld import MetaworldEnv

TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
ROBOT_PREFIXES = ["right_", "rightclaw", "leftclaw", "rightpad", "leftpad", "hand", "mocap", "base", "pedestal",
                  "controller_box", "torso", "head", "screen"]  # 機器手臂自己的部件不算

n_success = {}
for row in csv.DictReader(open("course_ml/results/S0_per_episode.csv")):
    n_success[(row["task"], int(row["episode"]))] = int(row["n_success"])

envs = []  # 環境都不關（同一個程式裡關掉再建新的，之後的畫面會全黑）
rows = []
for task in TASKS:
    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos")
    envs.append(env)
    for k in range(1, 21):
        seed = 999 + k
        env.reset(seed=seed)
        raw = env._env
        model = raw.model
        fresh = copy.deepcopy(raw.data)  # 模擬狀態的複本，不影響原本的環境
        mujoco.mj_forward(model, fresh)  # 複本上重算位置 = 走第 1 步時會看到的位置（不含動作造成的移動）
        best_body = ""
        best_body_shift = 0.0
        for b in range(1, model.nbody):  # 0 是 world
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
            if any(name.startswith(p) for p in ROBOT_PREFIXES):
                continue
            shift = float(np.linalg.norm(fresh.xpos[b] - raw.data.xpos[b]))
            if shift > best_body_shift:
                best_body_shift = shift
                best_body = name
        goal_shift = ""
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "goal") >= 0:
            goal_shift = round(float(np.linalg.norm(fresh.site("goal").xpos - raw.data.site("goal").xpos)), 4)
        rows.append([task, k, seed, n_success[(task, k)], best_body, round(best_body_shift, 4), goal_shift])

out = open("course_ml/results/S0_stale_frame0.csv", "w", newline="")
writer = csv.writer(out)
writer.writerow(["task", "episode", "reset_seed", "n_success_of_18", "most_shifted_body", "body_shift_m", "goal_site_shift_m"])
writer.writerows(rows)
out.close()

print("task: positions with body shift > 1 cm | max body shift (body) | positions with goal-site shift > 1 cm | max goal shift")
for task in TASKS:
    t = [r for r in rows if r[0] == task]
    body = [r[5] for r in t]
    goal = [r[6] for r in t if r[6] != ""]
    names = sorted(set(r[4] for r in t if r[5] > 0.01))
    goal_text = f"{sum(g > 0.01 for g in goal):2d} | {max(goal):.4f}" if goal else " - | -"
    print(f"  {task:16s} {sum(b > 0.01 for b in body):2d} | {max(body):.4f} {names} | {goal_text}")
print("wrote course_ml/results/S0_stale_frame0.csv")
