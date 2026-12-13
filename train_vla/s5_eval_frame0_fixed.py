# S5：和 lerobot-eval 完全相同的評估，只多一件事：reset 之後重算一次物體位置，讓第 0 幀的畫面是真正的位置。
# 不修改 LeRobot 套件，只在這個程式執行時替換 MetaworldEnv.reset。
# 用法（參數和 lerobot-eval 相同）：
#   python course_ml/train_vla/s5_eval_frame0_fixed.py --policy.path=... --env.type=metaworld ...
import os
import sys

import mujoco
from lerobot.sim.integrations import metaworld as lerobot_metaworld

# 替換的程式寫在最外層（不放進 if __name__ == "__main__"），因為環境跑在 forkserver 開的子行程裡，
# forkserver 啟動時會重新載入這個檔案，子行程才會拿到替換後的 reset。
original_reset = lerobot_metaworld.MetaworldEnv.reset
fix_announced = False


def reset_with_fresh_frame0(self, seed=None, **kwargs):
    global fix_announced  # 每個行程只印一次「已啟用」
    observation, info = original_reset(self, seed=seed, **kwargs)
    raw = self._env
    # reset_model 最後改了物體／目標的位置但沒有重算，mj_forward 只重算位置，不推進時間
    mujoco.mj_forward(raw.model, raw.data)
    curr_obs = raw._get_curr_obs_combined_no_goal()
    # 和 SawyerXYZEnv.reset 一樣：第 0 幀的「前一幀」等於自己
    raw._prev_obs = curr_obs.copy()
    raw_obs = raw._get_obs()
    # 用重算後的狀態重新畫圖、組成給策略的觀測
    observation = self._format_raw_obs(raw_obs)
    if not fix_announced:
        print("[s5] frame-0 fix active in pid", os.getpid(), file=sys.stderr, flush=True)
        fix_announced = True
    return observation, info


lerobot_metaworld.MetaworldEnv.reset = reset_with_fresh_frame0

if __name__ == "__main__":
    from lerobot.scripts.lerobot_eval import main

    sys.argv = ["lerobot-eval"] + sys.argv[1:]
    main()
