# R0：做一份只含 10 個任務、動作裁到 [-1, 1] 的本機資料集（500 集），用 LeRobotDataset 的建立 API 重寫
# 執行（在 repo 根目錄）：source course_ml/env_mw.sh && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python course_ml/train_vla/make_r_dataset.py <輸出資料夾> [只做前幾集]
# 正式版輸出到 course_ml/outputs/r/dataset（repo_id local/metaworld_r10_clip）；第二個參數只在試跑時用
# 集數順序：依原 episode_index 由小到大，新的第 k 集 = splits.csv 裡 N=50 那 500 集中第 k 小的原 episode_index
# 除了 action 換成裁切後的值，其他欄位（影像、狀態、39 維、reward、success、task_id、任務文字）照原資料集逐幀寫入
import csv
import io
import sys
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dst_root = sys.argv[1]
src = LeRobotDatasetMetadata("lerobot/metaworld_mt50")

episodes = []
for row in csv.DictReader(open("course_ml/data/splits.csv")):
    if row["n_demos"] == "50":
        episodes.append(int(row["episode_index"]))
episodes = sorted(episodes)
if len(sys.argv) > 2:
    episodes = episodes[:int(sys.argv[2])]
print("source root:", src.root)
print("episodes to copy:", len(episodes))

# 自訂欄位 = 原資料集的欄位扣掉 LeRobot 自己會填的 5 個（add_frame 不接受這 5 個）
default_keys = ["timestamp", "frame_index", "episode_index", "index", "task_index"]
features = {}
for key in src.features:
    if key not in default_keys:
        features[key] = src.features[key]
print("features:", list(features))

# task_index → 任務文字（src.tasks 是以任務文字為 index、有 task_index 欄的表）
task_text = {}
for text in src.tasks.index:
    task_text[int(src.tasks.loc[text, "task_index"])] = text

dst = LeRobotDataset.create(repo_id="local/metaworld_r10_clip", fps=src.fps, features=features, root=dst_root,
                            robot_type=src.robot_type, use_videos=False, image_writer_threads=8)

start = time.perf_counter()
n_clipped = np.zeros(4, dtype=np.int64)
raw_min = np.full(4, np.inf)
raw_max = np.full(4, -np.inf)
table = None
table_path = None
for k, episode in enumerate(episodes):
    path = src.root / src.get_data_file_path(episode)
    # 同一個 parquet 檔通常裝好幾集，換檔時才重新讀，避免同一個 100 MB 的檔讀好幾次
    if path != table_path:
        table = pq.read_table(path)
        table_path = path
    ep_table = table.filter(pc.equal(table["episode_index"], episode)).sort_by("frame_index")
    d = ep_table.to_pydict()
    for i in range(ep_table.num_rows):
        raw_action = np.array(d["action"][i], dtype=np.float32)
        n_clipped += np.abs(raw_action) > 1.0
        raw_min = np.minimum(raw_min, raw_action)
        raw_max = np.maximum(raw_max, raw_action)
        frame = {
            "observation.image": np.array(Image.open(io.BytesIO(d["observation.image"][i]["bytes"]))),
            "observation.state": np.array(d["observation.state"][i], dtype=np.float32),
            "action": np.clip(raw_action, -1.0, 1.0),
            # 形狀 (1,) 的欄位在 parquet 裡可能存成純量或長度 1 的串列，reshape(1) 兩種都變成 (1,)
            "next.reward": np.array(d["next.reward"][i], dtype=np.float32).reshape(1),
            "next.success": np.array(d["next.success"][i], dtype=bool).reshape(1),
            "observation.environment_state": np.array(d["observation.environment_state"][i], dtype=np.float32),
            "task_id": np.array(d["task_id"][i], dtype=np.int16).reshape(1),
            "task": task_text[d["task_index"][i]],
        }
        dst.add_frame(frame)
    dst.save_episode()
    if (k + 1) % 50 == 0 or k + 1 == len(episodes):
        print(f"episodes done: {k + 1}/{len(episodes)} | seconds: {time.perf_counter() - start:.0f}", flush=True)

dst.finalize()
print("seconds:", round(time.perf_counter() - start, 1))
print("raw action min:", raw_min, "| max:", raw_max)
print("values clipped per dim (|a| > 1):", n_clipped)
print("dst root:", dst.root)
