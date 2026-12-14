# 印出 lerobot-train 的 --dataset.episodes。每一組（JetArm 是方塊顏色、SO-101 是任務）各自用固定 seed 洗牌：
#   SO-101：每組前 10 集留作驗證集（不參與任何訓練），之後依序取 N 集，所以 N=10 的集數都包含在 N=25、N=50 裡
#   JetArm：只有 51 集，不另留驗證集；N 是三種顏色合計（10＝4+3+3、25＝9+8+8、50＝17+17+16），沒被 N=50 選到的 1 集當驗證集
# 用法：python episodes.py jetarm 10 ／ python episodes.py so101 25 ／ python episodes.py so101 heldout
import os
import random
import sys

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

dataset_key = sys.argv[1]
which = sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))

if dataset_key == "jetarm":
    meta = LeRobotDatasetMetadata("DevanshL/jetarm_color_sort")
    n_heldout = 0
else:
    meta = LeRobotDatasetMetadata("local/so101_rc5", root=here + "/datasets/so101_rc5")
    n_heldout = 10

# JetArm 每種顏色要取幾集
per_color = {
    "10": {"red": 4, "green": 3, "blue": 3},
    "25": {"red": 9, "green": 8, "blue": 8},
    "50": {"red": 17, "green": 17, "blue": 16},
}

groups = {}
episode_indices = meta.episodes["episode_index"]
episode_tasks = meta.episodes["tasks"]
for i in range(len(episode_indices)):
    task = episode_tasks[i][0]
    if dataset_key == "jetarm":
        key = "red" if "red" in task else ("green" if "green" in task else "blue")
    else:
        key = task
    if key not in groups:
        groups[key] = []
    groups[key].append(int(episode_indices[i]))

chosen = []
for key in sorted(groups):
    episodes = sorted(groups[key])
    random.Random(0).shuffle(episodes)
    if dataset_key == "jetarm":
        if which == "heldout":
            chosen += episodes[per_color["50"][key]:]
        else:
            chosen += episodes[:per_color[which][key]]
    else:
        if which == "heldout":
            chosen += episodes[:n_heldout]
        else:
            chosen += episodes[n_heldout:n_heldout + int(which)]

print("[" + ",".join(str(e) for e in sorted(chosen)) + "]")
