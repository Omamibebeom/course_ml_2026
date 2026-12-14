# 離線驗證：載入 checkpoint，在沒訓練過的驗證集上每隔幾幀預測一段動作，和資料集裡人實際做的動作比，算平均絕對誤差
# 同時也是 CLAUDE.md §8 的通過條件 ③：checkpoint 能重新載入並完成前向計算
# 注意：這是「動作預測得準不準」，不是任務成功率；成功率要上實機（JetArm）才量得到
# 用法：python offline_eval.py <checkpoint 的 pretrained_model 資料夾> <jetarm 或 so101> <輸出的 json>
import json
import os
import subprocess
import sys

import torch
# X-VLA：機器 B（ROCm、gfx1201）的 MIOpen 卷積在 bf16 會算出錯誤結果，run_job.sh 會設 NO_CUDNN=1 改用 PyTorch 內建卷積
if os.environ.get("NO_CUDNN") == "1":
    torch.backends.cudnn.enabled = False
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

checkpoint_dir = sys.argv[1]
dataset_key = sys.argv[2]
out_path = sys.argv[3]
here = os.path.dirname(os.path.abspath(__file__))
horizon = 10   # 只比每段預測的前 10 步：三個模型的 chunk 長度不同（X-VLA 30、SmolVLA 50、ACT 100）

config = PreTrainedConfig.from_pretrained(checkpoint_dir)
policy = get_policy_class(config.type).from_pretrained(checkpoint_dir, config=config)
policy.to("cuda")
policy.eval()
preprocessor, postprocessor = make_pre_post_processors(config, pretrained_path=checkpoint_dir)

# 驗證集的集數由 episodes.py 決定（和訓練選集用同一套規則）
# 例外：環境變數 EVAL_EPISODES（JSON 清單）可以指定別的集數，EVAL_STRIDE 指定取樣間隔；eval_ext.sh 用它做「N=25 沒用到的 26 集」驗證
if os.environ.get("EVAL_EPISODES"):
    heldout = json.loads(os.environ["EVAL_EPISODES"])
else:
    heldout_text = subprocess.run([sys.executable, here + "/episodes.py", dataset_key, "heldout"], capture_output=True, text=True).stdout
    heldout = json.loads(heldout_text)
if dataset_key == "jetarm":
    dataset = LeRobotDataset("DevanshL/jetarm_color_sort", episodes=heldout, video_backend="pyav")
    stride = 1    # JetArm 的驗證集只有 1 集，每一幀都取
else:
    dataset = LeRobotDataset("local/so101_rc5", root=here + "/datasets/so101_rc5", episodes=heldout, video_backend="pyav")
    stride = 15   # 30 fps：每 0.5 秒取一幀
stride = int(os.environ.get("EVAL_STRIDE", stride))

episode_of_frame = [int(x) for x in dataset.hf_dataset["episode_index"]]
all_actions = dataset.hf_dataset["action"]
action_std = torch.as_tensor(dataset.meta.stats["action"]["std"]).float()

errors = []             # 每個取樣幀：前 horizon 步、每個動作維度的絕對誤差
for i in range(0, len(dataset) - horizon, stride):
    # 這一幀之後的 horizon 步都要在同一集裡，才有真實動作可以比
    if episode_of_frame[i] != episode_of_frame[i + horizon - 1]:
        continue
    item = dataset[i]
    batch = {}
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.unsqueeze(0)
        elif isinstance(value, str):
            batch[key] = [value]
    batch = preprocessor(batch)
    torch.manual_seed(0)   # flow matching 從隨機雜訊開始，固定 seed 讓每次驗證可重現
    policy.reset()
    with torch.no_grad():
        chunk = policy.predict_action_chunk(batch)
    predicted = postprocessor(chunk)[0, :horizon].float().cpu()
    truth = torch.stack([torch.as_tensor(all_actions[i + k]) for k in range(horizon)]).float()
    errors.append((predicted - truth).abs())

errors = torch.stack(errors)                  # [取樣幀數, horizon, 動作維度]
# 只算資料集裡有在動的維度：JetArm 的 servo5 整個資料集都是 0（標準差 0），算進去會變成 0/0
moving = [d for d in range(errors.shape[2]) if float(action_std[d]) > 1e-6]
arm = [d for d in moving if d < 5]            # 前 5 維是手臂關節，第 6 維（index 5）是夾爪
normalized = errors / action_std.clamp(min=1e-6)   # 除以資料集動作的標準差：沒有單位，JetArm 和 SO-101 才能互相比較
result = {
    "checkpoint": checkpoint_dir,
    "policy_type": config.type,
    "heldout_episodes": heldout,
    "stride": stride,
    "n_samples": int(errors.shape[0]),
    "horizon": horizon,
    "moving_dims": moving,
    "has_nan": bool(torch.isnan(errors).any()),
    "mae_arm": float(errors[:, :, arm].mean()),        # 資料集原本的單位（JetArm 是弧度）
    "mae_gripper": float(errors[:, :, 5].mean()),
    "mae_first_step": float(errors[:, 0, moving].mean()),
    "nmae_all": float(normalized[:, :, moving].mean()),
    "nmae_arm": float(normalized[:, :, arm].mean()),
    "nmae_gripper": float(normalized[:, :, 5].mean()),
    "mae_per_dim": [round(float(x), 4) for x in errors.mean(dim=(0, 1))],
}
json.dump(result, open(out_path, "w"), indent=2)
print(json.dumps(result))
