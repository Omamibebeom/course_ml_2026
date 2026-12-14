#!/bin/bash
# 下載資料集。jetarm：DevanshL/jetarm_color_sort；so101：RoboColosseum 的 5 個 SO-101 資料集，
# 下載後合併成一個 5 任務的資料集 datasets/so101_rc5（影片不重新編碼，只是接在一起）
# 用法：bash setup_data.sh jetarm ／ bash setup_data.sh so101
W=$HOME/hong-vla-work/jetarm_ml
source $W/env_b.sh
cd $W

if [ "$1" = jetarm ]; then
python - <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("DevanshL/jetarm_color_sort", video_backend="pyav")
print("jetarm | episodes:", ds.meta.total_episodes, "| frames:", ds.meta.total_frames, "| fps:", ds.meta.fps)
item = ds[0]
print({k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in item.items()})
PY
fi

if [ "$1" = so101 ]; then
# 這 5 個資料集在 Hub 上沒有 codebase 版本標籤，LeRobotDataset 直接下載會拒絕（get_safe_version）；
# 所以先用 snapshot_download 整包下載到 datasets/src/<名稱>，再從本機讀
python - <<'PY'
from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset
src = "datasets/src/"
for name in ["so101-stack-bowls", "so101-remove-screwdriver", "so101-upright-bottle", "so101-cube-drawer", "so101-stack-cubes"]:
    snapshot_download("RoboColosseum/" + name, repo_type="dataset", revision="main", local_dir=src + name)
    ds = LeRobotDataset("RoboColosseum/" + name, root=src + name, video_backend="pyav")
    print(name, "| episodes:", ds.meta.total_episodes, "| frames:", ds.meta.total_frames, "| task:", list(ds.meta.tasks.index))
PY
S=$W/datasets/src
lerobot-edit-dataset --new_repo_id local/so101_rc5 --new_root $W/datasets/so101_rc5 --operation.type merge \
  --operation.repo_ids "['RoboColosseum/so101-stack-bowls', 'RoboColosseum/so101-remove-screwdriver', 'RoboColosseum/so101-upright-bottle', 'RoboColosseum/so101-cube-drawer', 'RoboColosseum/so101-stack-cubes']" \
  --operation.roots "['$S/so101-stack-bowls', '$S/so101-remove-screwdriver', '$S/so101-upright-bottle', '$S/so101-cube-drawer', '$S/so101-stack-cubes']"
python - <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
root = "datasets/so101_rc5"
ds = LeRobotDataset("local/so101_rc5", root=root, video_backend="pyav")
print("merged | episodes:", ds.meta.total_episodes, "| frames:", ds.meta.total_frames, "| tasks:", list(ds.meta.tasks.index))
# 讀最後一集的一幀，確認合併後的影片位置對得上
last = ds.meta.episodes[ds.meta.total_episodes - 1]
item = ds[int(last["dataset_from_index"])]
print("last episode first frame:", {k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in item.items()})
PY
# 合併後讀得到資料才放 .ready（run_job.sh 等這個檔案才開始跑 SO-101 的工作）
if [ $? -eq 0 ]; then touch $W/datasets/so101_rc5/.ready; echo "[setup so101 done]"; else echo "[setup so101 FAILED]"; fi
fi
