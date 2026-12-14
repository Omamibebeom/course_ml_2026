# 複製兩份 lerobot/smolvla_base，只把 config.json 的 input_features 改成資料集實際有的 6 維 state 與相機
# （和課程 train_vla/make_smolvla_base_mw.py 同一個作法）
# 原因：直接用 lerobot/smolvla_base，checkpoint 會留著 camera1～3，之後上實機時相機數量對不起來
# 權重與其他檔案原封不動複製
# 用法：python make_smolvla_bases.py
import json
import os
import shutil

from huggingface_hub import snapshot_download

here = os.path.dirname(os.path.abspath(__file__))
src_dir = snapshot_download("lerobot/smolvla_base", local_files_only=True)
print("source:", src_dir)

targets = {
    # JetArm：一台裝在手臂上的相機，256×256
    "smolvla_base_jetarm": {
        "observation.state": {"type": "STATE", "shape": [6]},
        "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
    },
    # SO-101：前方相機 → camera1、手腕相機 → camera2（訓練時用 --rename_map 對應），480×640
    "smolvla_base_so101": {
        "observation.state": {"type": "STATE", "shape": [6]},
        "observation.images.camera1": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.camera2": {"type": "VISUAL", "shape": [3, 480, 640]},
    },
}
for name, features in targets.items():
    out_dir = os.path.join(here, "bases", name)
    os.makedirs(out_dir, exist_ok=True)
    for file_name in sorted(os.listdir(src_dir)):
        # 快取裡的檔案是符號連結，shutil.copy 會複製它指向的真正檔案
        shutil.copy(os.path.join(src_dir, file_name), os.path.join(out_dir, file_name))
    config_path = os.path.join(out_dir, "config.json")
    config = json.load(open(config_path))
    config["input_features"] = features
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    print(name, "| files:", sorted(os.listdir(out_dir)), "| input_features:", list(json.load(open(config_path))["input_features"]))
