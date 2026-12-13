# 存一筆 Meta-World 的觀測（第 0 集第 0 幀），格式和 samples/sample_obs.pt 相同：資料集的 key、沒有 batch 維度、影像是 0～1 的浮點數、task 字串
# 給 check_checkpoint_mw.py 用（K5 通過條件 ③：checkpoint 能重新載入並完成一次前向計算）
# 用法（先 source course_ml/env_mw.sh）：HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python course_ml/train_vla/make_sample_obs_mw.py
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = "lerobot/metaworld_mt50"
sample_path = "course_ml/samples/sample_obs_mw.pt"

# 不選集數，才會沿用 K4 建好的完整 Arrow 快取；選集數會另建一份
dataset = LeRobotDataset(repo_id)
item = dataset[0]

sample_obs = {
    "observation.state": item["observation.state"],
    "observation.image": item["observation.image"],
    "task": item["task"],
}
torch.save(sample_obs, sample_path)

print("saved:", sample_path)
for key in sample_obs:
    value = sample_obs[key]
    if isinstance(value, torch.Tensor):
        print(key, "|", tuple(value.shape), "|", value.dtype)
    else:
        print(key, "|", repr(value))
print("recorded action at this frame:", [round(x, 4) for x in item["action"].tolist()])
