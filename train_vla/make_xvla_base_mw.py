# S4：複製一份 lerobot/xvla-base，只把 config.json 的 input_features 改成 Meta-World 實際有的兩項：一台相機（image）、4 維 state
# 和 K5 對 SmolVLA 的做法相同（make_smolvla_base_mw.py）。原因：xvla-base 的輸入清單是 image、image2、image3 與 8 維 state，
#   命令列的 --policy.input_features 只會合併、刪不掉多的相機，lerobot-eval 比對模擬器時會停下來
# 少的兩個視角由 modeling_xvla.py 的 _prepare_images 補全黑影像並遮掉（num_image_views=3 不變）；state 正規化是 IDENTITY，補零到 max_state_dim=20
# 權重檔與其他檔案原封不動複製；訓練時用 --policy.path=course_ml/outputs/xvla_base_mw
# 用法（先 source course_ml/env_mw.sh）：python course_ml/train_vla/make_xvla_base_mw.py
import json
import os
import shutil

from huggingface_hub import snapshot_download

repo_id = "lerobot/xvla-base"
out_dir = "course_ml/outputs/xvla_base_mw"

# local_files_only：只從本機快取找（階段 0 的 A4 已下載），不連網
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
    "observation.images.image": {"type": "VISUAL", "shape": [3, 480, 480]},
    "observation.state": {"type": "STATE", "shape": [4]},
}
with open(config_path, "w") as f:
    json.dump(config, f, indent=4)
print("input_features after:", json.load(open(config_path))["input_features"])
