# R0 驗證：本機資料集和原資料集 lerobot/metaworld_mt50 對照
# 執行（在 repo 根目錄）：source course_ml/env_mw.sh && HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python course_ml/train_vla/check_r_dataset.py course_ml/outputs/r/dataset
# (1) 集數、每任務集數、每集幀數 (2) 裁切後 action 的最大最小值，且逐值等於「原 action 裁到 [-1, 1]」
# (3) 任務文字和模擬器（MetaworldEnv.task_description，lerobot-eval 給 policy 的句子）逐一比對 (4) 隨機 3 集逐幀比對影像與狀態
import csv
import io
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.sim.integrations.metaworld import MetaworldEnv

dst = LeRobotDatasetMetadata("local/metaworld_r10_clip", root=sys.argv[1])
src = LeRobotDatasetMetadata("lerobot/metaworld_mt50")

# 新的第 k 集 = splits.csv 裡 N=50 那 500 集中第 k 小的原 episode_index（make_r_dataset.py 的寫法）
episodes = []
for row in csv.DictReader(open("course_ml/data/splits.csv")):
    if row["n_demos"] == "50":
        episodes.append(int(row["episode_index"]))
episodes = sorted(episodes)
task_name = {}
num_frames = {}
for row in csv.DictReader(open("course_ml/data/episodes.csv")):
    task_name[int(row["episode_index"])] = row["task_name"]
    num_frames[int(row["episode_index"])] = int(row["num_frames"])

print("(1) total_episodes:", dst.total_episodes, "| total_frames:", dst.total_frames)
counts = {}
text_of_task = {}
length_mismatch = 0
for k in range(dst.total_episodes):
    name = task_name[episodes[k]]
    counts[name] = counts.get(name, 0) + 1
    text_of_task.setdefault(name, set()).add(dst.episodes[k]["tasks"][0])
    if dst.episodes[k]["length"] != num_frames[episodes[k]]:
        length_mismatch += 1
print("    episodes per task:", counts)
print("    episodes whose length differs from the original:", length_mismatch)

# 只讀 action 與索引欄，不讀影像欄
tables = []
for path in sorted(dst.root.glob("data/*/*.parquet")):
    tables.append(pq.read_table(path, columns=["action", "episode_index", "frame_index"]))
table = pa.concat_tables(tables)
order = np.lexsort((table["frame_index"].to_numpy(), table["episode_index"].to_numpy()))
dst_action = pc.list_flatten(table["action"]).to_numpy().reshape(-1, 4)[order]
npz = np.load("course_ml/data/metaworld_mt50_state.npz")
mask = np.isin(npz["episode_index"], episodes)  # npz 依 (episode_index, frame_index) 排序，和新資料集的順序相同
expected = np.clip(npz["action"][mask], -1.0, 1.0)
print("(2) action min:", dst_action.min(axis=0), "| max:", dst_action.max(axis=0))
print("    frames:", len(dst_action), "| original frames of these episodes:", int(mask.sum()))
print("    equal to clip(original action) for every value:", np.array_equal(dst_action, expected))
print("    meta/stats.json action min:", np.round(dst.stats["action"]["min"], 4), "| max:", np.round(dst.stats["action"]["max"], 4))
print("    meta/stats.json action mean:", np.round(dst.stats["action"]["mean"], 4), "| std:", np.round(dst.stats["action"]["std"], 4))

print("(3) task text vs simulator")
for name in counts:
    sim_text = MetaworldEnv(task=name).task_description
    texts = sorted(text_of_task[name])
    print(f"    {name}: equal={texts == [sim_text]} | dataset={texts} | simulator={sim_text!r}")

rng = np.random.default_rng(0)
picks = sorted(rng.choice(dst.total_episodes, size=3, replace=False).tolist())
print("(4) random episodes (rng seed 0):", picks, "-> original", [episodes[k] for k in picks])
for k in picks:
    a = pq.read_table(dst.root / dst.get_data_file_path(k))
    a = a.filter(pc.equal(a["episode_index"], k)).sort_by("frame_index").to_pydict()
    b = pq.read_table(src.root / src.get_data_file_path(episodes[k]))
    b = b.filter(pc.equal(b["episode_index"], episodes[k])).sort_by("frame_index").to_pydict()
    image_mismatch = 0
    for i in range(len(b["frame_index"])):
        image_a = np.array(Image.open(io.BytesIO(a["observation.image"][i]["bytes"])))
        image_b = np.array(Image.open(io.BytesIO(b["observation.image"][i]["bytes"])))
        if not np.array_equal(image_a, image_b):
            image_mismatch += 1
    same = {}
    for key in ["observation.state", "observation.environment_state", "next.reward", "next.success", "task_id",
                "frame_index", "timestamp"]:
        same[key] = np.array_equal(np.array(a[key]), np.array(b[key]))
    same["action == clip(original)"] = np.array_equal(np.array(a["action"], dtype=np.float32),
                                                       np.clip(np.array(b["action"], dtype=np.float32), -1.0, 1.0))
    print(f"    new {k} / original {episodes[k]} ({task_name[episodes[k]]}): frames {len(a['frame_index'])} vs "
          f"{len(b['frame_index'])} | images differing: {image_mismatch} | {same}")
