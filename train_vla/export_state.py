# T0：從 lerobot/metaworld_mt50 匯出每一幀的 39 維狀態、4 維動作與索引（不讀影像欄位），另存每集一列的 episodes.csv，給組員用
# 執行（在 repo 根目錄）：source course_ml/env_mw.sh && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python course_ml/train_vla/export_state.py
# npz 的 key：environment_state (幀數, 39)、action (幀數, 4)、action_clipped (幀數, 4)、episode_index、frame_index、task_id；依 (episode_index, frame_index) 排序
# action 是原資料集的值；action_clipped 是裁到 [-1, 1] 的值（R0 加的，和 R 階段訓練用的資料集同一個規則）
import glob
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.sim.integrations.metaworld import TASK_NAME_TO_ID

repo_id = "lerobot/metaworld_mt50"
out_dir = "course_ml/data"
npz_path = out_dir + "/metaworld_mt50_state.npz"
csv_path = out_dir + "/episodes.csv"
columns = ["observation.environment_state", "action", "episode_index", "frame_index", "task_id"]

meta = LeRobotDatasetMetadata(repo_id)
files = sorted(glob.glob(str(meta.root) + "/data/*/*.parquet"))
print("root:", meta.root)
print("parquet files:", len(files))

start = time.perf_counter()
tables = []
for path in files:
    # 只讀 columns 列出的欄位：parquet 每一欄分開存，observation.image 那一欄不會從磁碟讀進來，也就不會解碼
    tables.append(pq.read_table(path, columns=columns))
table = pa.concat_tables(tables)
print("read seconds:", round(time.perf_counter() - start, 1))

# list 欄位先攤平成一長串數字（pc.list_flatten），再排成 (幀數, 維度)
environment_state = pc.list_flatten(table["observation.environment_state"]).to_numpy().reshape(-1, 39)
action = pc.list_flatten(table["action"]).to_numpy().reshape(-1, 4)
episode_index = table["episode_index"].to_numpy()
frame_index = table["frame_index"].to_numpy()
task_id = table["task_id"].to_numpy()

# 先依 episode_index、再依 frame_index 排序（np.lexsort 以最後一個 key 為主），讓每一集的幀連在一起且照順序
order = np.lexsort((frame_index, episode_index))
environment_state = environment_state[order]
action = action[order]
episode_index = episode_index[order]
frame_index = frame_index[order]
task_id = task_id[order]

# 模擬器會把 action 裁到 [-1, 1]（K2），R 階段的訓練資料也用裁切後的值
action_clipped = np.clip(action, -1.0, 1.0)

os.makedirs(out_dir, exist_ok=True)
np.savez_compressed(npz_path, environment_state=environment_state, action=action, action_clipped=action_clipped,
                    episode_index=episode_index, frame_index=frame_index, task_id=task_id)

# task_id → 任務名稱：把 LeRobot 的 TASK_NAME_TO_ID（名稱 → 編號）反過來查
task_name = {}
for name in TASK_NAME_TO_ID:
    task_name[TASK_NAME_TO_ID[name]] = name

num_frames = np.bincount(episode_index)
starts = np.where(frame_index == 0)[0]
with open(csv_path, "w") as f:
    print("episode_index,task_id,task_name,num_frames", file=f)
    for row in starts:
        episode = episode_index[row]
        print(episode, task_id[row], task_name[int(task_id[row])], num_frames[episode], sep=",", file=f)

print("frames:", len(episode_index), "| expected:", meta.total_frames, "| match:", len(episode_index) == meta.total_frames)
print("episodes:", len(starts), "| expected:", meta.total_episodes, "| match:", len(starts) == meta.total_episodes)
print("environment_state:", environment_state.shape, environment_state.dtype, "| action:", action.shape, action.dtype)
print("action_clipped:", action_clipped.shape, action_clipped.dtype, "| min:", action_clipped.min(axis=0), "| max:", action_clipped.max(axis=0))
print(npz_path, "| MB:", round(os.path.getsize(npz_path) / 1e6, 2))
print(csv_path, "| KB:", round(os.path.getsize(csv_path) / 1e3, 1))
