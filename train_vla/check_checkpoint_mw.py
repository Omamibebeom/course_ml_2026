# K5 通過條件 ③：存出的 checkpoint 能重新載入，並完成一次前向計算（CLAUDE.md §8）
# 內容和 scripts/check_checkpoint.py 相同，只把輸入改成參數：那支腳本寫死 SO100 的 samples/sample_obs.pt，而且不能改它
# 用法（先 source course_ml/env_mw.sh）：
#   python course_ml/train_vla/check_checkpoint_mw.py <checkpoint 的 pretrained_model 資料夾> course_ml/samples/sample_obs_mw.pt
import sys

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

checkpoint_dir = sys.argv[1]
sample_path = sys.argv[2]

config = PreTrainedConfig.from_pretrained(checkpoint_dir)
policy = get_policy_class(config.type).from_pretrained(checkpoint_dir, config=config)
policy.to("cuda")
policy.eval()
preprocessor, postprocessor = make_pre_post_processors(config, pretrained_path=checkpoint_dir)
print("loaded:", checkpoint_dir, "| type:", config.type, "| chunk_size:", config.chunk_size,
      "| n_action_steps:", config.n_action_steps)
# 印出 checkpoint 設定檔記錄的輸入／輸出特徵與形狀（{key: 形狀} 的字典）
print("input_features:", {key: tuple(ft.shape) for key, ft in config.input_features.items()})
print("output_features:", {key: tuple(ft.shape) for key, ft in config.output_features.items()})

sample_obs = torch.load(sample_path)
batch = preprocessor(sample_obs)
with torch.no_grad():
    action_chunk = policy.predict_action_chunk(batch)
actions = postprocessor(action_chunk)

print("action chunk shape:", tuple(actions.shape), "| dtype:", actions.dtype, "| has NaN:", torch.isnan(actions).any().item())
print("first predicted action:", [round(x, 4) for x in actions[0, 0].tolist()])
