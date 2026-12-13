# K3：探測 lerobot/metaworld_mt50，不做完整下載。比照 scripts/probe_dataset.py。
# 第一段只下載 meta/（約 2 MB）：整個資料集的 episode／frame 數、fps、features、任務文字、每個任務幾集、統計。
# 第二段只載前 3 集（LeRobotDataset 的 episodes 參數只下載這 3 集所在的檔案）：第一筆 action、每集第 0／1 幀的狀態，
# 並把每集第 0、1 幀存成 PNG，檢查目標球位置與影像方向。
# 用法（先 source course_ml/env_mw.sh）：
#   HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python course_ml/train_vla/probe_metaworld.py
import os

import numpy as np
import torch
from huggingface_hub import constants
from PIL import Image

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = "lerobot/metaworld_mt50"
episodes = [0, 1, 2]
frame_dir = "course_ml/outputs/k3"

print("HF_HOME:", constants.HF_HOME, "| implicit token disabled:", constants.HF_HUB_DISABLE_IMPLICIT_TOKEN)

print("=== part 1: metadata only (meta/) ===")
meta = LeRobotDatasetMetadata(repo_id)
print("root:", meta.root)
print("revision:", meta.revision, "| codebase_version:", meta.info.codebase_version, "| robot_type:", meta.robot_type)
print("episodes:", meta.total_episodes, "| frames:", meta.total_frames, "| fps:", meta.fps, "| tasks:", meta.total_tasks)
print("camera_keys:", meta.camera_keys, "| video_keys:", meta.video_keys)
print("data_path:", meta.data_path, "| data_files_size_in_mb:", meta.data_files_size_in_mb)

print("--- features ---")
for key, feature in meta.features.items():
    print(key, "| dtype:", feature["dtype"], "| shape:", feature["shape"], "| names:", feature.get("names"))

episodes_per_task = {}
for tasks in meta.episodes["tasks"]:
    for task in tasks:
        episodes_per_task[task] = episodes_per_task.get(task, 0) + 1

print("--- tasks (task_index | episodes | text) ---")
for task in meta.tasks.index:
    print(meta.tasks.loc[task, "task_index"], "|", episodes_per_task.get(task, 0), "|", task)
counts = list(episodes_per_task.values())
print("tasks that have episodes:", len(episodes_per_task), "| episodes per task min:", min(counts), "| max:", max(counts))
print("first 3 episodes' tasks:", [meta.episodes[ep]["tasks"] for ep in episodes])

lengths = list(meta.episodes["length"])
print("episode length | min:", min(lengths), "| max:", max(lengths), "| mean:", round(sum(lengths) / len(lengths), 1))

# 統計值來自 meta/stats.json，涵蓋整個資料集，不需要下載資料本身
for key in ["action", "observation.state", "observation.environment_state"]:
    if key in meta.stats:
        print("--- per-dimension statistics over the whole dataset:", key, "---")
        stats = meta.stats[key]
        for i in range(len(stats["mean"])):
            print(i, "| min:", round(float(stats["min"][i]), 4), "| max:", round(float(stats["max"][i]), 4),
                  "| mean:", round(float(stats["mean"][i]), 4), "| std:", round(float(stats["std"][i]), 4))

print("--- files that loading episodes", episodes, "will download ---")
paths = []
for ep in episodes:
    path = str(meta.get_data_file_path(ep))
    if path not in paths:
        paths.append(path)
    for key in meta.video_keys:
        path = str(meta.get_video_file_path(ep, key))
        if path not in paths:
            paths.append(path)
print(paths)

print("=== part 2: load only episodes", episodes, "===")
dataset = LeRobotDataset(repo_id, episodes=episodes)
print("root:", dataset.root)
print("selected episodes:", dataset.num_episodes, "| frames:", dataset.num_frames)

print("--- dataset[0] (what the dataloader returns) ---")
item = dataset[0]
for key, value in item.items():
    # 影像、state、action 是 tensor，task 是字串，分開印
    if isinstance(value, torch.Tensor):
        print(key, "| shape:", tuple(value.shape), "| dtype:", value.dtype,
              "| min:", round(value.float().min().item(), 4), "| max:", round(value.float().max().item(), 4))
    else:
        print(key, "|", type(value).__name__, "|", repr(value))

print("--- first action ---")
print(item["action"].tolist())

camera_key = meta.camera_keys[0]
os.makedirs(frame_dir, exist_ok=True)
start = 0
for ep in episodes:
    length = meta.episodes[ep]["length"]
    frame0 = dataset[start]
    frame1 = dataset[start + 1]
    print("--- episode", ep, "| task:", frame0["task"], "| length:", length,
          "| episode_index, frame_index of item", start, ":", frame0["episode_index"].item(), frame0["frame_index"].item(), "---")
    print("state frame0:", np.round(frame0["observation.state"].numpy(), 4))
    print("action frame0:", np.round(frame0["action"].numpy(), 4))
    if "observation.environment_state" in frame0:
        env0 = frame0["observation.environment_state"].numpy()
        env1 = frame1["observation.environment_state"].numpy()
        print("env_state frame0 [0:4] hand xyz + gripper:", np.round(env0[0:4], 4))
        print("env_state frame0 [4:11] object pos + quat:", np.round(env0[4:11], 4))
        print("env_state frame0 [36:39] goal:", np.round(env0[36:39], 4), "| frame1 [36:39]:", np.round(env1[36:39], 4))
    # 影像在 dataset 裡是 (3, H, W)、0～1 的浮點數；permute 把它換成 (H, W, 3)，再乘 255 轉成 uint8 才能存成 PNG
    image0 = (frame0[camera_key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    image1 = (frame1[camera_key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(image0).save(frame_dir + "/ep" + str(ep) + "_frame0.png")
    Image.fromarray(image1).save(frame_dir + "/ep" + str(ep) + "_frame1.png")
    start = start + length
print("saved frames to", frame_dir)
