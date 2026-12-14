# 做兩份 lerobot/xvla-base：config.json 的影像欄位只留資料集實際有的相機（JetArm 1 台、SO-101 2 台），
# num_image_views 改成實際相機數，state 改成 6 維；權重檔用符號連結指回 HF 快取（不複製 3.5 GB）
# 原因（2026-12-14 機器 B 實驗 dbg_A～E）：base 設定有 3 個影像欄位，相機不足的會補全黑影像並遮罩；
#   bf16 訓練時 JetArm（補 2 個）第 2 步梯度就變 NaN、SO-100（補 1 個）梯度範數卡在約 1000；float32 正常但慢 3 倍；
#   關掉 hipBLASLt（TORCH_BLAS_PREFER_HIPBLASLT=0）沒有改善
# 用法：python make_xvla_bases.py
import json
import os
import shutil

from huggingface_hub import snapshot_download

here = os.path.dirname(os.path.abspath(__file__))
src_dir = snapshot_download("lerobot/xvla-base", local_files_only=True)
print("source:", src_dir, "| files:", sorted(os.listdir(src_dir)))

targets = {
    "xvla_base_jetarm": {
        "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
        "observation.state": {"type": "STATE", "shape": [6]},
    },
    "xvla_base_so101": {
        "observation.images.image": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.image2": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.state": {"type": "STATE", "shape": [6]},
    },
}
for name, features in targets.items():
    out_dir = os.path.join(here, "bases", name)
    os.makedirs(out_dir, exist_ok=True)
    for file_name in sorted(os.listdir(src_dir)):
        src = os.path.realpath(os.path.join(src_dir, file_name))
        dst = os.path.join(out_dir, file_name)
        if os.path.lexists(dst):
            os.remove(dst)
        if os.path.getsize(src) > 100 * 1024 * 1024:
            os.symlink(src, dst)      # 大檔（權重）用符號連結
        else:
            shutil.copy(src, dst)
    config_path = os.path.join(out_dir, "config.json")
    config = json.load(open(config_path))
    config["input_features"] = features
    config["num_image_views"] = sum(1 for f in features.values() if f["type"] == "VISUAL")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    saved = json.load(open(config_path))
    print(name, "| input_features:", list(saved["input_features"]), "| num_image_views:", saved["num_image_views"])
