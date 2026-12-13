# 複製一份 lerobot/smolvla_base，只把 config.json 的 input_features 改成 Meta-World 實際有的兩項：4 維 state、一台相機（camera1）
# 原因：直接用 --policy.path=lerobot/smolvla_base 訓練，checkpoint 會沿用它的 state 6 維與 camera1～3，lerobot-eval 比對模擬器時會停下來；
#       命令列的 --policy.input_features 只會合併進原本的清單，刪不掉 camera2、camera3（K6 前兩次的錯誤）
# 權重檔與其他檔案原封不動複製；訓練時改用 --policy.path=course_ml/outputs/smolvla_base_mw
# 用法（先 source course_ml/env_mw.sh）：python course_ml/train_vla/make_smolvla_base_mw.py
import json
import os
import shutil

from huggingface_hub import snapshot_download

repo_id = "lerobot/smolvla_base"
out_dir = "course_ml/outputs/smolvla_base_mw"

# local_files_only：只從本機快取找（階段 0 已下載），不連網
src_dir = snapshot_download(repo_id, local_files_only=True)
print("source:", src_dir)
os.makedirs(out_dir, exist_ok=True)
for name in sorted(os.listdir(src_dir)):
    # 快取裡的檔案是符號連結，shutil.copy 會複製它指向的真正檔案
    shutil.copy(os.path.join(src_dir, name), os.path.join(out_dir, name))
    print("copied:", name, "|", os.path.getsize(os.path.join(out_dir, name)), "bytes")

config_path = os.path.join(out_dir, "config.json")
config = json.load(open(config_path))
print("input_features before:", config["input_features"])
config["input_features"] = {
    "observation.state": {"type": "STATE", "shape": [4]},
    "observation.images.camera1": {"type": "VISUAL", "shape": [3, 480, 480]},
}
with open(config_path, "w") as f:
    json.dump(config, f, indent=4)
print("input_features after:", json.load(open(config_path))["input_features"])
