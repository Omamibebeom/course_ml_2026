# S5（X-VLA）：第 0 幀修正（s5_eval_frame0_fixed.py）加上 X-VLA 動作轉 float32（xvla_eval_fp32.py），其餘和 lerobot-eval 完全相同
# 2026-12-15 使用者同意用第 0 幀修正版重評 X-VLA；兩個替換都照原本的程式，不修改 LeRobot 套件
# 用法（參數和 lerobot-eval 相同）：
#   python course_ml/train_vla/s5_eval_frame0_fixed_xvla.py --policy.path=... --env.type=metaworld ...
import sys

# 這行 import 會替換 MetaworldEnv.reset（第 0 幀修正）。寫在最外層，因為環境子行程（forkserver）啟動時會重新載入這個檔案
import s5_eval_frame0_fixed  # noqa: F401
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

select_action_bf16 = XVLAPolicy.select_action


def select_action_fp32(self, batch, **kwargs):
    # **kwargs：其他關鍵字參數（例如 noise）原樣傳給原本的 select_action
    return select_action_bf16(self, batch, **kwargs).float()


if __name__ == "__main__":
    # 策略只在主行程執行，所以只在主行程替換（和 xvla_eval_fp32.py 相同）
    XVLAPolicy.select_action = select_action_fp32
    print("[s5] X-VLA select_action 的輸出轉成 float32", file=sys.stderr, flush=True)
    from lerobot.scripts.lerobot_eval import main

    sys.argv = ["lerobot-eval"] + sys.argv[1:]
    main()
