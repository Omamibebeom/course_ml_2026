# S5 檢查：s5_eval_frame0_fixed.py 的 reset 是否 (1) 讓第 0 幀位置正確，(2) 只改第 0 幀，第 1 步之後和原本完全相同
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s5_check_frame0.py
# 輸出：course_ml/results/S5_frame0_check.csv
import copy
import csv
import sys

import mujoco
import numpy as np

sys.path.insert(0, "course_ml/train_vla")
import s5_eval_frame0_fixed as s5  # 載入時就替換了 MetaworldEnv.reset

from lerobot.sim.integrations.metaworld import MetaworldEnv

TASKS = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
N_TRAJ_SEEDS = 3  # 每個任務前幾個位置做「走 T_STEPS 步」的比較
T_STEPS = 30

envs = []  # 環境都不關（同一個程式裡關掉再建新的，之後的畫面會全黑）
rows = []
for task in TASKS:
    env_fix = MetaworldEnv(task=task, obs_type="pixels_agent_pos")
    env_old = MetaworldEnv(task=task, obs_type="pixels_agent_pos")
    envs.append(env_fix)
    envs.append(env_old)
    for k in range(1, 21):
        seed = 999 + k
        obs_fix, _ = env_fix.reset(seed=seed)  # 替換後的 reset
        obs_old, _ = s5.original_reset(env_old, seed=seed)  # LeRobot 原本的 reset

        # (1) 第 0 幀還差多少：在複本上 mj_forward，看所有物體與 goal site 會不會再移動
        shifts = []
        for env in [env_fix, env_old]:
            raw = env._env
            fresh = copy.deepcopy(raw.data)
            mujoco.mj_forward(raw.model, fresh)
            shift = float(np.max(np.linalg.norm(fresh.xpos - raw.data.xpos, axis=1)))
            shift = max(shift, float(np.max(np.linalg.norm(fresh.site_xpos - raw.data.site_xpos, axis=1))))
            shifts.append(shift)

        # 兩邊的物體真正位置、手臂狀態應該一樣，只有畫面和 obs 的物體位置不同
        same_state = float(np.max(np.abs(env_fix._env.data.qpos - env_old._env.data.qpos)))
        agent_pos_diff = float(np.max(np.abs(obs_fix["agent_pos"] - obs_old["agent_pos"])))
        pixel_diff = float(np.mean(np.abs(obs_fix["pixels"].astype(int) - obs_old["pixels"].astype(int))))

        # drawer-open：示範資料第 0 幀的把手 x 等於目標 x，修正後應該也相等
        handle_goal_gap = ""
        if task == "drawer-open-v3":
            curr = env_fix._env._get_curr_obs_combined_no_goal()
            handle_goal_gap = round(abs(float(curr[4] - env_fix._env._get_pos_goal()[0])), 6)

        # (2) 兩邊用同一串隨機動作走 T_STEPS 步，第 1 步之後的模擬狀態與畫面應該完全一樣
        traj_state_diff = ""
        traj_pixel_diff = ""
        if k <= N_TRAJ_SEEDS:
            rng = np.random.default_rng(seed)
            traj_state_diff = 0.0
            traj_pixel_diff = 0.0
            for t in range(T_STEPS):
                action = rng.uniform(-1, 1, size=4).astype(np.float32)
                o_fix, r_fix, term_fix, trunc_fix, _ = env_fix.step(action)
                o_old, r_old, term_old, trunc_old, _ = env_old.step(action)
                d = max(float(np.max(np.abs(env_fix._env.data.qpos - env_old._env.data.qpos))),
                        float(np.max(np.abs(env_fix._env.data.qvel - env_old._env.data.qvel))),
                        abs(float(r_fix) - float(r_old)))
                traj_state_diff = max(traj_state_diff, d)
                traj_pixel_diff = max(traj_pixel_diff, float(np.max(np.abs(o_fix["pixels"].astype(int) - o_old["pixels"].astype(int)))))
                if term_fix or term_old:
                    break

        rows.append([task, k, seed, round(shifts[1], 4), shifts[0], same_state, agent_pos_diff, round(pixel_diff, 3),
                     handle_goal_gap, traj_state_diff, traj_pixel_diff])

out = open("course_ml/results/S5_frame0_check.csv", "w", newline="")
writer = csv.writer(out)
writer.writerow(["task", "episode", "reset_seed", "old_frame0_shift_m", "fixed_frame0_shift_m", "qpos_diff",
                 "agent_pos_diff", "frame0_mean_pixel_diff", "drawer_handle_goal_x_gap_fixed",
                 "traj_max_state_diff", "traj_max_pixel_diff"])
writer.writerows(rows)
out.close()

print("task: max old shift | max fixed shift | max qpos diff | max agent_pos diff | frame0 pixel diff (max) | traj state diff | traj pixel diff")
for task in TASKS:
    t = [r for r in rows if r[0] == task]
    traj = [r for r in t if r[9] != ""]
    print(f"  {task:16s} {max(r[3] for r in t):.4f} | {max(r[4] for r in t):.2e} | {max(r[5] for r in t):.1e} | "
          f"{max(r[6] for r in t):.1e} | {max(r[7] for r in t):.3f} | {max(r[9] for r in traj):.1e} | {max(r[10] for r in traj):.0f}")
gaps = [r[8] for r in rows if r[8] != ""]
print("drawer-open fixed |handle x - goal x| max:", max(gaps))
print("wrote course_ml/results/S5_frame0_check.csv")
