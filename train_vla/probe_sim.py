# K2：用 LeRobot 0.7.0 的方式建立 Meta-World 環境，reset 後走 100 步隨機動作，
# 印出觀測、動作空間、一集最多幾步、成功欄位，量繪圖速度，最後印出實際負責繪圖的 OpenGL 實作。
# 用法（先 source course_ml/env_mw.sh）：
#   MUJOCO_GL=egl python course_ml/train_vla/probe_sim.py pick-place-v3 course_ml/outputs/k2/sim_frame_egl.png
import os
import sys
import time

import numpy as np
from PIL import Image

from lerobot.envs.configs import MetaworldEnvConfig
from lerobot.envs.factory import make_env
from lerobot.sim.integrations.metaworld import DIFFICULTY_TO_TASKS, TASK_DESCRIPTIONS

task = sys.argv[1]
frame_path = sys.argv[2]
n_steps = 100
seed = 1000

print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"))
print("tasks in metaworld_config.json:", len(TASK_DESCRIPTIONS))
print("difficulty groups:", {group: len(names) for group, names in DIFFICULTY_TO_TASKS.items()})
print("task", task, "| available:", task in TASK_DESCRIPTIONS, "| description:", TASK_DESCRIPTIONS.get(task))

# 和 lerobot-eval 一樣：先建 EnvConfig，再用 make_env 建向量環境（1 個環境，在主行程裡跑）
cfg = MetaworldEnvConfig(task=task)
t0 = time.perf_counter()
envs = make_env(cfg, n_envs=1, use_async_envs=False)
t_make = time.perf_counter() - t0
env = envs[task][0]
print("make_env s:", round(t_make, 3), "| suites:", list(envs.keys()), "| task ids:", list(envs[task].keys()))

print("--- LeRobot descriptor (what a policy sees) ---")
descriptor = env.descriptor
for feature in descriptor.features:
    print("feature", feature.name, feature.shape, feature.dtype, feature.kind, feature.names)
action_feature = descriptor.action_feature
print("action", action_feature.shape, action_feature.dtype, action_feature.names)
print("fps", descriptor.fps, "| control_mode", descriptor.control_mode, "| robot_type", descriptor.robot_type)
print("max_episode_steps", descriptor.max_episode_steps)
print("vector env single_action_space:", env.single_action_space)

# 第一次 reset 才會載入 MuJoCo 模型、建立繪圖 context，所以單獨計時
t0 = time.perf_counter()
obs, info = env.reset(seed=seed)
t_reset = time.perf_counter() - t0
print("--- first reset ---")
print("first reset s:", round(t_reset, 3))
for key in obs:
    print("obs", key, obs[key].shape, obs[key].dtype)
print("observation.state:", obs["observation.state"][0])
print("info:", info)

# 往下兩層是內部屬性：LeRobot 的 MetaworldEnv，以及 Meta-World 自己的環境；只用來印出原始設定
raw_env = env._envs[0]
mw_env = raw_env._env
print("--- LeRobot MetaworldEnv ---")
print("observation_space:", raw_env.observation_space)
print("action_space:", raw_env.action_space)
print("camera:", raw_env.camera_name, "| obs_type:", raw_env.obs_type)
print("--- Meta-World env ---")
print("class:", type(mw_env).__name__, "| max_path_length:", mw_env.max_path_length)
print("frame_skip:", mw_env.frame_skip, "| timestep s:", mw_env.model.opt.timestep, "| dt s:", mw_env.dt)
print("render width x height:", mw_env.width, "x", mw_env.height)
print("raw observation_space:", mw_env.observation_space)
print("raw action_space:", mw_env.action_space)

Image.fromarray(obs["observation.image"][0]).save(frame_path)
print("saved frame:", frame_path)

# 隨機動作：每一維在 [-1, 1] 均勻抽樣，固定亂數種子；每步都含物理模擬與一次 480x480 繪圖
rng = np.random.default_rng(seed)
step_times = []
for step in range(n_steps):
    action = rng.uniform(-1.0, 1.0, size=(1, 4)).astype(np.float32)
    t0 = time.perf_counter()
    obs, reward, terminated, truncated, info = env.step(action)
    step_times.append(time.perf_counter() - t0)
print("---", n_steps, "random steps ---")
print("last action:", action[0])
for key in obs:
    print("obs", key, obs[key].shape, obs[key].dtype)
print("observation.state:", obs["observation.state"][0])
print("reward", reward, "| terminated", terminated, "| truncated", truncated)
print("info:", info)
print("step ms: mean", round(1000 * float(np.mean(step_times)), 2), "| median", round(1000 * float(np.median(step_times)), 2), "| max", round(1000 * float(np.max(step_times)), 2))
print("env.step per s (physics + render):", round(n_steps / float(np.sum(step_times)), 1))

# 只量繪圖：不推進物理，連續 render 100 次
render_times = []
for i in range(n_steps):
    t0 = time.perf_counter()
    frame = raw_env.render()
    render_times.append(time.perf_counter() - t0)
print("render frame:", frame.shape, frame.dtype)
print("render-only frames per s:", round(n_steps / float(np.sum(render_times)), 1), "| median ms:", round(1000 * float(np.median(render_times)), 2))

# 再走一步 Meta-World 自己的環境，看原始觀測的長度與 info 欄位
raw_obs, raw_reward, raw_terminated, raw_truncated, raw_info = mw_env.step(action[0])
print("raw obs:", raw_obs.shape, raw_obs.dtype)
print("raw obs[:4] (= observation.state):", raw_obs[:4])
print("raw info keys:", sorted(raw_info.keys()))
print("raw info success:", raw_info["success"])

# 放在最後才 import：這時 mujoco 已依 MUJOCO_GL 建好繪圖 context，才問得到實際由誰繪圖（GPU 或 CPU 軟體繪圖）
from OpenGL import GL
print("GL_VENDOR:", GL.glGetString(GL.GL_VENDOR), "| GL_RENDERER:", GL.glGetString(GL.GL_RENDERER), "| GL_VERSION:", GL.glGetString(GL.GL_VERSION))
print("gymnasium viewer:", type(mw_env.mujoco_renderer.viewer).__name__, "| backend:", mw_env.mujoco_renderer.viewer.backend)
env.close()
