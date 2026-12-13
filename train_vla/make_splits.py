# R0：示範數清單。每個任務取 episode_index 最小的前 N 集（N = 10、25、50），存成 course_ml/data/splits.csv，給組員用
# 執行（在 repo 根目錄）：python course_ml/train_vla/make_splits.py
# episode_index 是原資料集 lerobot/metaworld_mt50 的編號（和 episodes.csv、metaworld_mt50_state.npz 相同）
import csv

tasks = ["reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3", "bin-picking-v3",
         "hammer-v3", "box-close-v3", "pick-place-v3", "assembly-v3", "shelf-place-v3"]
n_demos_list = [10, 25, 50]

rows = list(csv.DictReader(open("course_ml/data/episodes.csv")))

with open("course_ml/data/splits.csv", "w") as f:
    print("task,n_demos,episode_index", file=f)
    for task in tasks:
        episodes = sorted(int(r["episode_index"]) for r in rows if r["task_name"] == task)
        print(task, "| episodes in episodes.csv:", len(episodes), "| first 10:", episodes[:10])
        for n_demos in n_demos_list:
            for episode in episodes[:n_demos]:
                print(task, n_demos, episode, sep=",", file=f)
