# 印出 N 個示範時要給 lerobot-train 的 --dataset.episodes：splits.csv 的原 episode_index 換成本機資料集的集數
# 用法：python course_ml/train_vla/r_episodes.py 10  →  [0,1,...,9,50,51,...]
# 本機資料集的第 k 集 = N=50 那 500 集中第 k 小的原 episode_index（make_r_dataset.py 的寫法）
import csv
import sys

n_demos = sys.argv[1]
all_episodes = []
chosen = []
for row in csv.DictReader(open("course_ml/data/splits.csv")):
    if row["n_demos"] == "50":
        all_episodes.append(int(row["episode_index"]))
    if row["n_demos"] == n_demos:
        chosen.append(int(row["episode_index"]))
all_episodes = sorted(all_episodes)

local = []
for episode in chosen:
    local.append(all_episodes.index(episode))
print("[" + ",".join(str(k) for k in sorted(local)) + "]")
