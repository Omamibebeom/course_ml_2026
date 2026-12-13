# K4：完整下載 lerobot/metaworld_mt50，再用 LeRobotDataset 載入整個資料集，確認集數與幀數。
# 第一段的 snapshot_download 參數和 LeRobot 0.7.0 自己下載時相同（lerobot_dataset.py 的 _download），檔案會放在 LeRobot 之後讀取的同一個位置。
# 第二段第一次載入時，datasets 函式庫會把 parquet 轉成 Arrow 快取（$HF_HOME/datasets/parquet），之後訓練直接沿用。
# 中斷後重跑同一個指令即可續傳：已下載完的檔案會跳過，沒下載完的接著下載。
# 用法（先 source course_ml/env_mw.sh）：
#   HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python course_ml/train_vla/download_metaworld.py
import time

import numpy as np
from huggingface_hub import constants, snapshot_download

from lerobot.datasets.dataset_metadata import CODEBASE_VERSION
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import get_safe_version
from lerobot.utils.constants import HF_LEROBOT_HUB_CACHE

repo_id = "lerobot/metaworld_mt50"
expected_episodes = 2500
expected_frames = 204806

print("HF_HOME:", constants.HF_HOME, "| implicit token disabled:", constants.HF_HUB_DISABLE_IMPLICIT_TOKEN)

print("=== part 1: download all files ===")
revision = get_safe_version(repo_id, CODEBASE_VERSION)
print("revision:", revision, "| cache_dir:", HF_LEROBOT_HUB_CACHE)
t0 = time.perf_counter()
root = snapshot_download(repo_id, repo_type="dataset", revision=revision, cache_dir=HF_LEROBOT_HUB_CACHE)
t1 = time.perf_counter()
print("download seconds:", round(t1 - t0, 1), "| root:", root)

print("=== part 2: load the whole dataset (first load builds the Arrow cache) ===")
t0 = time.perf_counter()
dataset = LeRobotDataset(repo_id)
t1 = time.perf_counter()
print("load seconds:", round(t1 - t0, 1), "| root:", dataset.root)

# 下面的數字都從實際載入的資料算，不用 meta 裡寫的總數（dataset.num_frames 在沒選集數時只是回傳 meta 的數字）
rows = len(dataset.hf_dataset)
# 把 episode_index 整欄一次取出（pyarrow 欄位轉成 numpy 陣列），比逐筆讀快得多
episode_index = dataset.hf_dataset.data.column("episode_index").to_numpy()
# bincount：第 i 格是數值 i 出現的次數，也就是第 i 集實際有幾幀
frames_per_episode = np.bincount(episode_index)
episodes_found = int((frames_per_episode > 0).sum())
lengths = np.array(dataset.meta.episodes["length"])
mismatched = int((frames_per_episode != lengths).sum())

print("parquet files under data/:", len(list((dataset.root / "data").glob("*/*.parquet"))))
print("frames in data:", rows, "| expected:", expected_frames, "| match:", rows == expected_frames)
print("episodes in data:", episodes_found, "| expected:", expected_episodes, "| match:", episodes_found == expected_episodes)
print("episodes whose frame count differs from meta length:", mismatched)
